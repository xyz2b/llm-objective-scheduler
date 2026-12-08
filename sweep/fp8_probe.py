"""在 FP8 服务上先验证工具调用，再验证接近 4096 token 的长上下文回复。"""
import json
import subprocess
import uuid
from urllib.request import Request, urlopen

import server
from results import BENCH, json_file


def check(model, folder):
    with (folder / "tool_probe.json").open("w") as log:
        try:
            subprocess.run([str(server.PY), str(BENCH / "verify_tools.py"), model],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
            tool_error = None
        except subprocess.SubprocessError as exc:
            tool_error = exc
    from workloads import chat_encoder
    tok, encode = chat_encoder(server.MODELS[model][0])
    prefix = "The archive code is LEMON-4729.\n"
    filler = ("The morning shift checked the temperature and filed its routine report. " * 500)
    ids = tok.encode(filler, add_special_tokens=False).ids
    question = "\nWhat is the archive code? Answer with exactly this sentence: The archive code is <code>."
    n = 4050
    for _ in range(5):
        messages = [{"role": "user", "content": prefix + tok.decode(ids[:n]) + question}]
        tokens = encode(messages)
        if abs(len(tokens) - 4096) <= 5:
            break
        n += 4096 - len(tokens)
    else:
        raise ValueError("长上下文探针构造失败")
    body = dict(model=model, messages=messages, temperature=0, max_completion_tokens=48,
                cache_salt=uuid.uuid4().hex, chat_template_kwargs={"enable_thinking": False})
    req = Request(server.URL + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        reply = json.load(response)
    json_file(folder / "long_probe.json", dict(request=body, reply=reply))
    if (reply["choices"][0]["message"]["content"].strip() != "The archive code is LEMON-4729."
            or abs(reply["usage"]["prompt_tokens"] - 4096) > 5):
        raise ValueError("长上下文回复未通过逐字核对，保留原始响应")

    if tool_error is not None:
        raise ValueError(f"工具调用探针失败：{tool_error}") from tool_error
