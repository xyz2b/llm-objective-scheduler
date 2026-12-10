"""静态循环的执行层、KV 层、物理权重与日志页大小四本账。"""
import json
import struct
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from control_loop.advisor import _kv_bytes
from search.cluster_grid import cluster_configs, search
from search.parallel_grid import parallel_hardware, validate_profile_pair
from simulator import RequestSpec
from simulator.types import CapacityError
from spec import parse
from .calibration_logs import service_settings
from .model import CostModel
from .parallel import ParallelCostModel, validate_parallel
from .profile import DEFAULT_PROFILE, EnvironmentProfile, load_profile
from .registry import effective_exec_layers, effective_kv_layers, validate_loop_config
from .test_stage6a_arch_parallel import log_text
from .weights import checkpoint


class LoopTopologyTests(unittest.TestCase):
    def test_profile_defaults_are_read_only(self):
        env = load_profile(DEFAULT_PROFILE)
        sparse = {k: v for k, v in env.model.items() if k != "num_hidden_layers"}
        for model, expected in [(sparse, (1, None, 1)), (sparse | {"num_loop_steps": 4}, (4, None, 4)),
                                (sparse | {"num_hidden_layers": 24, "num_loop_steps": 4}, (4, 24, 4))]:
            with self.subTest(expected=expected):
                original = model.copy()
                self.assertEqual(validate_loop_config(model), expected)
                self.assertEqual(replace(env, model=model).summary()["model"], original)
                self.assertEqual(model, original)
                if expected[1] is None:
                    for derive in (effective_exec_layers, effective_kv_layers):
                        with self.assertRaisesRegex(ValueError, "num_hidden_layers"):
                            derive(model)

    def test_invalid_dimensions_at_profile_and_parallel_boundaries(self):
        doc = load_profile(DEFAULT_PROFILE).document()
        base = {k: v for k, v in doc["model"].items() if k != "num_hidden_layers"}
        cases = [
            ({"num_recurrent_layers": 1}, "指定 num_recurrent_layers 时须同时提供 num_hidden_layers"),
            ({"num_recurrent_layers": 9, "num_hidden_layers": 8}, "num_recurrent_layers 不能超过 num_hidden_layers"),
            ({"num_loop_steps": 4, "kv_loop_multiplier": 5}, "kv_loop_multiplier 不能超过 num_loop_steps"),
        ]
        for field in ("num_loop_steps", "num_recurrent_layers", "kv_loop_multiplier", "num_hidden_layers"):
            cases.extend(({"num_hidden_layers": 8, field: value}, field) for value in (-1, 0, True, 2.0))
        for dims, message in cases:
            model = base | dims
            with self.subTest(dims=dims):
                with self.assertRaisesRegex(ValueError, message):
                    EnvironmentProfile.from_document(doc | {"model": model})
                with self.assertRaisesRegex(ValueError, message):
                    validate_parallel(model, 1, 1)

    def test_profile_pair_compares_resolved_dimensions(self):
        env = load_profile(DEFAULT_PROFILE)
        base = replace(env, model=env.model | dict(num_hidden_layers=24, num_loop_steps=4))
        default = replace(env, model=env.model | dict(num_hidden_layers=24))
        same = replace(base, model=base.model | dict(num_recurrent_layers=24, kv_loop_multiplier=4))
        validate_profile_pair(base, same)
        for other in (default, replace(base, model=base.model | {"kv_loop_multiplier": 1}),
                      replace(same, model=same.model | {"num_hidden_layers": 32})):
            with self.assertRaisesRegex(ValueError, "不匹配"):
                validate_profile_pair(base, other)

    def test_four_reference_models(self):
        for name, layers, core, steps, copies, heads, executed, stored, bf16 in [
            ("Qwen3-32B", 64, 64, 1, 1, 8, 64, 64, 262144),
            ("Ouro-1.4B", 24, 24, 4, 4, 16, 96, 96, 786432),
            ("MELT", 24, 24, 4, 1, 16, 96, 24, 196608),
            ("Huginn-0125", 8, 4, 32, 4, 16, 132, 20, 163840),
        ]:
            model = dict(architecture="dense", num_hidden_layers=layers, num_recurrent_layers=core,
                         num_loop_steps=steps, kv_loop_multiplier=copies, num_heads=16, num_kv_heads=heads,
                         hidden_size=2048, head_dim=128)
            with self.subTest(name=name):
                self.assertEqual(effective_exec_layers(model), executed)
                self.assertEqual(effective_kv_layers(model), stored)
                for dtype in ("auto", "bf16", "fp8_e4m3"):
                    expected = bf16 // 2 if dtype.startswith("fp8") else bf16
                    top = SimpleNamespace(current_engine=SimpleNamespace(kv_cache_dtype=dtype), kv_bytes_per_token=None)
                    _, (cfg,) = cluster_configs({"mode": "disaggregated"}, 2, model, kv_cache_dtype=dtype)
                    self.assertEqual(cfg.kv_bytes_per_token, expected)
                    self.assertEqual(_kv_bytes(top, SimpleNamespace(model=model)), expected)
        hybrid = SimpleNamespace(model=model | {"architecture": "hybrid"})
        with self.assertRaises(CapacityError):
            _kv_bytes(top, hybrid)
        top.kv_bytes_per_token = 37
        self.assertEqual(_kv_bytes(top, hybrid), 37)
        _, (cfg,) = cluster_configs({"mode": "disaggregated", "kv_bytes_per_token": 37}, 2, model)
        self.assertEqual(cfg.kv_bytes_per_token, 37)

    def test_cluster_search_uses_profile_kv_dtype(self):
        env = load_profile(DEFAULT_PROFILE)
        env = replace(env, model=env.model | dict(num_hidden_layers=24, num_loop_steps=4, num_heads=16,
                      hidden_size=2048, num_kv_heads=16), baseline=env.baseline | {"kv_cache_dtype": "fp8"})
        spec = parse(dict(name="KV", description="FP8 transfer", model=env.model["served_name"],
                          workload={"name": "mixed", "rate": 1}, primary={"metric": "ttft_ms_p99", "direction": "minimize"},
                          cluster={"mode": "disaggregated", "replicas": 2}, search_space=dict(
                              max_num_batched_tokens=[512], max_num_seqs=[16], policies=["fcfs"],
                              epp={"scorer_profiles": ["llm_d_default"], "shed_profiles": ["no_shed"]})))
        result = search(spec, [RequestSpec("one", 0, 16, 2)], profile=env)
        self.assertEqual(result["recommended"]["epp"]["kv_bytes_per_token"], 393216)

    def test_tp_ep_rounds_and_physical_capacity(self):
        env = load_profile(DEFAULT_PROFILE)
        physical = env.model | dict(num_hidden_layers=24, num_kv_heads=16, num_heads=16, hidden_size=2048)
        loop = physical | dict(num_loop_steps=4)
        single = CostModel.load(env.cost_path)
        plain, repeated, unfolded = (ParallelCostModel(single, cfg, 4, interconnect="pcie")
                                     for cfg in (physical, loop, physical | dict(num_hidden_layers=96)))
        for key in ("alpha_step_ms", "beta_step_ms_per_tok"):
            self.assertEqual(getattr(repeated, key), getattr(unfolded, key))
            self.assertEqual(getattr(repeated, key), 4 * getattr(plain, key))
        env = replace(env, gpu=env.gpu | dict(usable_vram_gib=70, weight_gib=3))
        b, s = map(int, next(iter(env.hardware_table)).split("/"))
        blocks = [parallel_hardware(replace(env, model=m), b, s, 4, False, 1)["kv_blocks"] for m in (physical, loop)]
        self.assertEqual(blocks, [env.hardware_table[f"{b}/{s}"]["kv_blocks"] * (4*70-3) // (70-3)] * 2)
        params = dict(num_experts=16, top_k=2)
        moe = ParallelCostModel(CostModel(architecture="moe", arch_params=params),
                                loop | params | {"architecture": "moe"}, 4, ep=True, interconnect="pcie")
        self.assertEqual(moe.alpha_step_ms, 96 * 30 / 1000)
        self.assertEqual(moe.alpha_ep_ms, 192 * 30 / 1000)
        payload = 2 * 2048 / 30e6
        self.assertEqual(moe.beta_step_ms_per_tok, 96 * 1.5 * payload)
        self.assertEqual(moe.beta_ep_ms_per_tok, 192 * .75 * 2 * payload)


def write_checkpoint(path, config, tensors):
    (path / "config.json").write_text(json.dumps(config))
    header = {}
    offset = 0
    for name, size in tensors.items():
        header[name] = dict(dtype="BF16", shape=[size // 2], data_offsets=[offset, offset + size])
        offset += size
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))


class WeightAndPageTests(unittest.TestCase):
    def test_uniform_weights_and_single_pass_contract(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            config = dict(num_hidden_layers=2, total_ut_steps=4, tie_word_embeddings=True)
            write_checkpoint(p, config, {"model.embed_tokens.weight": 8, "model.layers.0.weight": 16,
                                         "model.layers.1.weight": 16, "visual.proj": 6})
            legacy = dict(text_config=config, bytes=dict(text=32, embed=8, visual=6),
                          parameter_counts=dict(text=16, embed=4, visual=3), dtype_bytes={"BF16": 46},
                          total_bytes=46, forward_weight_bytes=40, tied_embeddings=True)
            self.assertEqual(checkpoint(p, num_loop_steps=1), legacy)
            self.assertEqual(checkpoint(p), legacy | dict(forward_weight_bytes=136, vram_forward_weight_bytes=40,
                                                         num_loop_steps=4))
            self.assertEqual(checkpoint(p, num_recurrent_layers=1)["forward_weight_bytes"], 88)
            (p / "config.json").write_text(json.dumps(config | {"num_hidden_layers": 3}))
            self.assertEqual(checkpoint(p, num_recurrent_layers=1)["forward_weight_bytes"], 72)
            with self.assertRaisesRegex(ValueError, "num_loop_steps"):
                checkpoint(p, num_loop_steps=True)
            del config["num_hidden_layers"]
            (p / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "拆分"):
                checkpoint(p, num_recurrent_layers=1)

    def test_named_core_has_priority_over_layer_ratio(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            config = dict(total_ut_steps=32, text_config=dict(n_layers=8, n_layers_in_recurrent_block=4))
            write_checkpoint(p, config, {"transformer.wte.weight": 8, "transformer.prelude.0.weight": 6,
                                         "transformer.core_block.0.weight": 16, "transformer.coda.0.weight": 4,
                                         "lm_head.weight": 12})
            info = checkpoint(p)
            self.assertEqual((info["total_bytes"], info["vram_forward_weight_bytes"],
                              info["forward_weight_bytes"], info["num_loop_steps"]), (46, 38, 534, 32))
            self.assertEqual(checkpoint(p, num_loop_steps=1)["forward_weight_bytes"], 38)
            self.assertEqual(checkpoint(p, num_loop_steps=2, recurrent_prefixes=(".prelude.",))["forward_weight_bytes"], 44)

    def test_multi_group_alignment_and_mamba_guard(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "service.log"
            meta = dict(model=dict(served_name="sparse", weights_path="/weights", architecture="dense", max_model_len=4096),
                        baseline=dict(kv_cache_dtype="auto", max_num_batched_tokens=4096, max_num_seqs=256))
            base = log_text().replace("320000 tokens", "320001 tokens")
            align = "interface.py:935 Setting attention block size to 64 tokens so the quantized primary KV page fits\n"
            groups = [{"layers": ["a"], "block_size": 64}, {"layers": ["b"], "block_size": 64},
                      {"layers": [], "block_size": 32}]
            layout = "OBSERVER_CACHE_LAYOUT " + json.dumps({"groups": groups}) + "\n"
            for extra in (align, align + layout):
                log.write_text(base + extra)
                self.assertEqual(service_settings(log, meta)[1]["block_size"], 64)
            for extra, msg in [("", "容量"), (align + layout.replace('"b"], "block_size": 64', '"b"], "block_size": 32'), "group"),
                               (align + "to ensure that attention page size is >= mamba page size", "Mamba")]:
                log.write_text(base + extra)
                with self.assertRaisesRegex(ValueError, msg):
                    service_settings(log, meta)
