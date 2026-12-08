package integration

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	config "github.com/llm-d/llm-d-router/apix/config/v1"
	testnet "github.com/llm-d/llm-d-router/test/framework/net"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	health "google.golang.org/grpc/health/grpc_health_v1"
	"sigs.k8s.io/yaml"
)

type liveGateway struct {
	path, binary, log string
	addresses         [2]string
	backends          map[string]bool
	conn              *grpc.ClientConn
	busy              atomic.Int32
	scrapes           [2]atomic.Int64
	cfg               config.EndpointPickerConfig
}

func newGateway(t *testing.T) *liveGateway {
	t.Helper()
	dir := t.TempDir()
	g := &liveGateway{path: filepath.Join(dir, "epp_config.yaml"), binary: filepath.Join(dir, "epp-objective"),
		log: filepath.Join(dir, "epp.log"), backends: map[string]bool{}}
	build := exec.CommandContext(t.Context(), "go", "build", "-race", "-o", g.binary, "../../cmd/epp-objective")
	out, err := build.CombinedOutput()
	require.NoError(t, err, "%s", out)
	var eps strings.Builder
	eps.WriteString("endpoints:\n")
	for i := range g.addresses {
		mux := http.NewServeMux()
		mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, r *http.Request) {
			kv, queue := 0.05, 0
			if int32(i) == g.busy.Load() {
				kv, queue = 0.65, 3
			}
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			fmt.Fprintf(w, "# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc %g\n# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting %d\n# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 0\n", kv, queue)
			g.scrapes[i].Add(1)
		})
		mux.HandleFunc("POST "+chatPath, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"model":"qwen","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`)
		})
		srv := httptest.NewServer(mux)
		t.Cleanup(srv.Close)
		addr := srv.Listener.Addr().(*net.TCPAddr)
		g.addresses[i] = addr.String()
		g.backends[addr.String()] = true
		fmt.Fprintf(&eps, "- name: vllm-%d\n  namespace: default\n  address: %s\n  port: %q\n  labels:\n    llm-d.ai/engine-type: vllm\n", i, addr.IP, fmt.Sprint(addr.Port))
	}
	epPath := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(epPath, []byte(eps.String()), 0600))
	raw, err := os.ReadFile("../../../examples/fixtures/stage8b/priority_bands.yaml")
	require.NoError(t, err)
	raw = []byte(strings.Replace(string(raw), "/etc/epp/endpoints.yaml", epPath, 1))
	require.NoError(t, yaml.UnmarshalStrict(raw, &g.cfg))
	require.NoError(t, os.WriteFile(g.path, raw, 0600))
	return g
}

func (g *liveGateway) start(t *testing.T) {
	t.Helper()
	port, err := testnet.GetFreePort()
	require.NoError(t, err)
	hp, err := testnet.GetFreePort()
	require.NoError(t, err)
	log, err := os.Create(g.log)
	require.NoError(t, err)
	defer log.Close()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	t.Cleanup(cancel)
	cmd := exec.CommandContext(ctx, g.binary, "--config-file="+g.path, "--watch-config-file",
		fmt.Sprintf("--grpc-port=%d", port), fmt.Sprintf("--grpc-health-port=%d", hp),
		"--health-checking", "--metrics-port=0", "--secure-serving=false", "--enable-pprof=false",
		"--tracing=false", "--refresh-metrics-interval=50ms", "--zap-log-level=2", "--drain-timeout=1s")
	cmd.Stdout, cmd.Stderr = log, log
	cmd.Cancel = func() error { return cmd.Process.Signal(os.Interrupt) }
	cmd.WaitDelay = 5 * time.Second
	require.NoError(t, cmd.Start())
	t.Cleanup(func() {
		require.NoError(t, cmd.Process.Signal(os.Interrupt))
		err := cmd.Wait()
		logs := g.logs(t)
		require.NoError(t, err, "%s", logs)
		require.NotContains(t, logs, "Priority band not provisioned")
		require.NotContains(t, logs, "config reload failed")
	})
	dial := func(port int) *grpc.ClientConn {
		c, err := grpc.NewClient(fmt.Sprintf("127.0.0.1:%d", port), grpc.WithTransportCredentials(insecure.NewCredentials()))
		require.NoError(t, err)
		t.Cleanup(func() { c.Close() })
		return c
	}
	g.conn = dial(port)
	hc := health.NewHealthClient(dial(hp))
	require.Eventually(t, func() bool {
		c, stop := context.WithTimeout(t.Context(), time.Second)
		defer stop()
		res, err := hc.Check(c, &health.HealthCheckRequest{Service: "readiness"})
		return err == nil && res.GetStatus() == health.HealthCheckResponse_SERVING && g.scrapes[0].Load() > 1 && g.scrapes[1].Load() > 1
	}, 15*time.Second, 50*time.Millisecond)
}
func (g *liveGateway) logs(t *testing.T) string {
	b, err := os.ReadFile(g.log)
	require.NoError(t, err)
	return string(b)
}
func (g *liveGateway) send(t *testing.T, class, prompt string) result {
	t.Helper()
	r := request(t, g.conn, g.backends, class, prompt)
	require.Equal(t, 200, r.status)
	return r
}
func TestPriorityBandsValidation(t *testing.T) {
	g := newGateway(t)
	var priorities []int
	for _, band := range g.cfg.FlowControl.PriorityBands {
		priorities = append(priorities, int(band.Priority))
	}
	require.Equal(t, []int{10, 0, -10}, priorities)
	cmd := exec.CommandContext(t.Context(), g.binary, "--validate-config", "--config-file="+g.path, "--tracing=false")
	out, err := cmd.CombinedOutput()
	require.NoError(t, err, "%s", out)
	g.start(t)
	for _, tc := range []struct {
		class string
		wire  int
	}{{"chat", -10}, {"agent", 0}, {"batch", 10}} {
		r := g.send(t, tc.class, "priority probe")
		require.Equal(t, tc.wire, r.priority)
	}
	t.Log("strict YAML and --validate-config passed; +10/0/-10 served HTTP 200")
}
func TestWatchConfigHotReloadAndRollback(t *testing.T) {
	g := newGateway(t)
	configWithWeights := func(prefix, queue, kv float64) []byte {
		cfg := g.cfg.DeepCopy()
		for i, p := range cfg.SchedulingProfiles[0].Plugins {
			switch p.PluginRef {
			case "prefix-cache-scorer":
				cfg.SchedulingProfiles[0].Plugins[i].Weight = &prefix
			case "queue-scorer":
				cfg.SchedulingProfiles[0].Plugins[i].Weight = &queue
			case "kv-cache-utilization-scorer":
				cfg.SchedulingProfiles[0].Plugins[i].Weight = &kv
			}
		}
		b, err := yaml.Marshal(cfg)
		require.NoError(t, err)
		return b
	}
	write := func(raw []byte) {
		require.NoError(t, os.WriteFile(g.path+".next", raw, 0600))
		require.NoError(t, os.Rename(g.path+".next", g.path))
	}
	initial := configWithWeights(1, 10, 10)
	write(initial)
	g.busy.Store(1)
	g.start(t)
	prefix := strings.Repeat("Shared conversation history. ", 256)
	require.Equal(t, g.addresses[0], g.send(t, "chat", prefix+"warm").endpoint)
	g.busy.Store(0)
	// Wait for the pressure swap before probing a shorter branch of the warmed prefix.
	deadline := time.Now().Add(5 * time.Second)
	for g.send(t, "chat", "unrelated").endpoint != g.addresses[1] {
		require.True(t, time.Now().Before(deadline))
		time.Sleep(20 * time.Millisecond)
	}
	require.Equal(t, g.addresses[1], g.send(t, "chat", prefix[:len(prefix)/2]).endpoint)
	transition := func(raw []byte, generation int, want string) {
		write(raw)
		deadline := time.Now().Add(8 * time.Second)
		probes := 0
		for strings.Count(g.logs(t), "config reload completed") < generation {
			g.send(t, "chat", "continuity probe")
			probes++
			require.True(t, time.Now().Before(deadline), "reload deadline: %s", g.logs(t))
			time.Sleep(20 * time.Millisecond)
		}
		require.Equal(t, want, g.send(t, "chat", prefix+"next").endpoint)
		t.Logf("reload %d: %d continuity probes HTTP 200, shared-prefix destination %s", generation, probes, want)
	}
	transition(configWithWeights(100, 1, 1), 1, g.addresses[0])
	transition(initial, 2, g.addresses[1])
}
