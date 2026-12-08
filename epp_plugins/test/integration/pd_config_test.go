package integration

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	config "github.com/llm-d/llm-d-router/apix/config/v1"
	discovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/file"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/yaml"
)

func TestGeneratedPDConfiguration(t *testing.T) {
	dir := "../../../examples/fixtures/pd_2p2d_bundle"
	raw, err := os.ReadFile(filepath.Join(dir, "epp_config.yaml"))
	require.NoError(t, err)
	var cfg config.EndpointPickerConfig
	require.NoError(t, yaml.UnmarshalStrict(raw, &cfg))
	require.Equal(t, "llm-d.ai/v1", cfg.APIVersion)
	require.Len(t, cfg.SchedulingProfiles, 2)
	for i, role := range []string{"prefill", "decode"} {
		require.Equal(t, role, cfg.SchedulingProfiles[i].Name)
		require.Equal(t, role+"-filter", cfg.SchedulingProfiles[i].Plugins[0].PluginRef)
	}
	var endpoints discovery.EndpointsFile
	raw, err = os.ReadFile(filepath.Join(dir, "endpoints.yaml"))
	require.NoError(t, err)
	require.NoError(t, yaml.UnmarshalStrict(raw, &endpoints))
	require.Len(t, endpoints.Endpoints, 4)
}

func TestStage8CPDBundles(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "epp-objective")
	out, err := exec.CommandContext(t.Context(), "go", "build", "-o", bin, "../../cmd/epp-objective").CombinedOutput()
	require.NoError(t, err, "%s", out)
	for p := 1; p <= 3; p++ {
		name := fmt.Sprintf("%dP%dD", p, 4-p)
		t.Run(name, func(t *testing.T) {
			dir := filepath.Join("../../../examples/fixtures/pd_bundles", name)
			raw, err := os.ReadFile(filepath.Join(dir, "epp_config.yaml"))
			require.NoError(t, err)
			var cfg config.EndpointPickerConfig
			require.NoError(t, yaml.UnmarshalStrict(raw, &cfg))
			require.Len(t, cfg.SchedulingProfiles, 2)
			require.Equal(t, "prefill", cfg.SchedulingProfiles[0].Name)
			require.Equal(t, "decode", cfg.SchedulingProfiles[1].Name)
			raw, err = os.ReadFile(filepath.Join(dir, "endpoints.yaml"))
			require.NoError(t, err)
			var endpoints discovery.EndpointsFile
			require.NoError(t, yaml.UnmarshalStrict(raw, &endpoints))
			require.Len(t, endpoints.Endpoints, 4)
			for i, ep := range endpoints.Endpoints {
				role, port := "prefill", 8000+i
				if i >= p {
					role, port = "decode", 8008+i
				}
				require.Equal(t, role, ep.Labels["llm-d.ai/role"])
				require.Equal(t, fmt.Sprint(port), ep.Port)
			}
			cmd := exec.CommandContext(t.Context(), bin, "--validate-config", "--config-file=epp_config.yaml", "--tracing=false")
			cmd.Dir = dir
			out, err := cmd.CombinedOutput()
			require.NoError(t, err, "%s", out)
		})
	}
}

func TestRenderedPrefixDeciderWithBands(t *testing.T) {
	root, err := filepath.Abs("../../..")
	require.NoError(t, err)
	python := filepath.Join(root, "bench", ".venv", "bin", "python")
	if _, err := os.Stat(python); os.IsNotExist(err) {
		python = "python3"
	}
	cmd := exec.CommandContext(t.Context(), python, "-c", `
from apply.epp_config import render_epp_config
from cost_model.profile import ROOT
from control_loop.stage8c_prepare import read
bundle = ROOT / "examples/fixtures/pd_bundles/2P2D"
doc = read(bundle / "recommendation.json")
doc["recommended"]["epp"]["pd_prompt_tokens"] = 512
doc["profile"]["model"]["architecture"] = "hybrid"
print(render_epp_config(doc, endpoints_path=bundle / "endpoints.yaml", include_priority_bands=True), end="")
`)
	cmd.Dir = root
	raw, err := cmd.Output()
	require.NoError(t, err)
	var cfg config.EndpointPickerConfig
	require.NoError(t, yaml.UnmarshalStrict(raw, &cfg))
	var priorities []int
	for _, band := range cfg.FlowControl.PriorityBands {
		priorities = append(priorities, band.Priority)
	}
	require.Equal(t, []int{10, 0, -10}, priorities)
	params := map[string]string{}
	for _, p := range cfg.Plugins {
		params[p.Type] = string(p.Parameters)
	}
	require.JSONEq(t, `{"promptTokens":512,"nonCachedTokens":512,"prefixMatchInfoProducerName":"approx-prefix-cache-producer"}`, params["prefix-based-pd-decider"])
	require.JSONEq(t, `{"deciders":{"prefill":"prefix-based-pd-decider"}}`, params["disagg-profile-handler"])
	require.Contains(t, params["approx-prefix-cache-producer"], `"excludeDecodeWhenDisaggregated":true`)
	path := filepath.Join(t.TempDir(), "epp_config.yaml")
	require.NoError(t, os.WriteFile(path, raw, 0600))
	out, err := exec.CommandContext(t.Context(), "go", "run", "../../cmd/epp-objective", "--validate-config", "--config-file="+path, "--tracing=false").CombinedOutput()
	require.NoError(t, err, "%s", out)
}

func TestStage9BMeasuredConfig(t *testing.T) {
	dir := os.Getenv("STAGE9B_BUNDLE")
	if dir == "" {
		dir = filepath.Join(t.TempDir(), "2P2D-bypass512")
		root, err := filepath.Abs("../../..")
		require.NoError(t, err)
		python := filepath.Join(root, "bench/.venv/bin/python")
		if _, err := os.Stat(python); os.IsNotExist(err) {
			python = "python3"
		}
		cmd := exec.CommandContext(t.Context(), python, "-c",
			"import sys; from pathlib import Path; from control_loop.stage9b_cloud_run import render_bypass; render_bypass(Path(sys.argv[1]))", dir)
		cmd.Dir = root
		out, err := cmd.CombinedOutput()
		require.NoError(t, err, "%s", out)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "epp_config.yaml"))
	require.NoError(t, err)
	var cfg config.EndpointPickerConfig
	require.NoError(t, yaml.UnmarshalStrict(raw, &cfg))
	require.Len(t, cfg.FlowControl.PriorityBands, 3)
	bin := filepath.Join(t.TempDir(), "epp-objective")
	out, err := exec.CommandContext(t.Context(), "go", "build", "-o", bin, "../../cmd/epp-objective").CombinedOutput()
	require.NoError(t, err, "%s", out)
	cmd := exec.CommandContext(t.Context(), bin, "--config-file=epp_config.yaml", "--validate-config", "--tracing=false")
	cmd.Dir = dir
	out, err = cmd.CombinedOutput()
	require.NoError(t, err, "%s", out)
	t.Log("yaml.UnmarshalStrict and epp-objective --validate-config passed for the rendered bundle")
}
