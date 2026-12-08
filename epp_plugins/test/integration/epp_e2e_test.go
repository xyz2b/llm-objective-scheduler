package integration

import (
	"bytes"
	"context"
	"encoding/json"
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

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-router/cmd/epp/runner"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	client "github.com/llm-d/llm-d-router/test/framework/epp"
	testnet "github.com/llm-d/llm-d-router/test/framework/net"
	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	health "google.golang.org/grpc/health/grpc_health_v1"
	"sigs.k8s.io/yaml"

	"llm-objective-scheduler/epp_plugins/pkg/plugins"
)

const mixed = "../../../examples/fixtures/mixed_bundle"
const chatPath = "/v1/chat/completions"

func configFor(t *testing.T, endpoints string) []byte {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(mixed, "epp_config.yaml"))
	require.NoError(t, err)
	path := []byte("/etc/epp/endpoints.yaml")
	require.Equal(t, 1, bytes.Count(raw, path))
	return bytes.Replace(raw, path, []byte(endpoints), 1)
}

// The runner owns process-wide flag and metric registries. Validate the alternate order in a fresh process.
func TestDetectorDependencyOrder(t *testing.T) {
	if path := os.Getenv("EPP_TEST_REVERSED_CONFIG"); path != "" {
		os.Args = []string{"epp-objective", "--validate-config", "--tracing=false", "--config-file=" + path}
		plugins.RegisterAll()
		require.NoError(t, runner.NewRunner().Run(t.Context()))
		return
	}
	ep, err := filepath.Abs(filepath.Join(mixed, "endpoints.yaml"))
	require.NoError(t, err)
	var cfg map[string]any
	require.NoError(t, yaml.Unmarshal(configFor(t, ep), &cfg))
	list := cfg["plugins"].([]any)
	var detector any
	var reordered []any
	for _, p := range list {
		if p.(map[string]any)["type"] == "concurrency-detector" {
			detector = p
		} else {
			reordered = append(reordered, p)
		}
	}
	require.NotNil(t, detector)
	cfg["plugins"] = append(reordered, detector)
	raw, err := yaml.Marshal(cfg)
	require.NoError(t, err)
	path := filepath.Join(t.TempDir(), "reversed.yaml")
	require.NoError(t, os.WriteFile(path, raw, 0600))
	cmd := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestDetectorDependencyOrder$")
	cmd.Env = append(os.Environ(), "EPP_TEST_REVERSED_CONFIG="+path)
	out, err := cmd.CombinedOutput()
	require.NoError(t, err, "%s", out)
}

func TestMixedExtProc(t *testing.T) {
	var overloaded atomic.Bool
	var scrapes [4]atomic.Uint64
	backends := make(map[string]bool)
	var endpoints strings.Builder
	endpoints.WriteString("endpoints:\n")
	for i := range scrapes {
		mux := http.NewServeMux()
		mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
			kv := 0.10
			if overloaded.Load() {
				kv = 0.78
			}
			w.Header().Set("Content-Type", "text/plain; version=0.0.4")
			fmt.Fprintf(w, "# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc %g\n# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting 0\n# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 0\n", kv)
			scrapes[i].Add(1)
		})
		mux.HandleFunc("POST "+chatPath, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"model":"qwen","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}}`)
		})
		srv := httptest.NewServer(mux)
		t.Cleanup(srv.Close)
		addr := srv.Listener.Addr().(*net.TCPAddr)
		backends[addr.String()] = true
		fmt.Fprintf(&endpoints, "- name: vllm-%d\n  namespace: default\n  address: %s\n  port: \"%d\"\n  labels:\n    llm-d.ai/engine-type: vllm\n", i, addr.IP, addr.Port)
	}

	dir := t.TempDir()
	epFile := filepath.Join(dir, "endpoints.yaml")
	require.NoError(t, os.WriteFile(epFile, []byte(endpoints.String()), 0600))
	cfgFile := filepath.Join(dir, "epp_config.yaml")
	require.NoError(t, os.WriteFile(cfgFile, configFor(t, epFile), 0600))

	port, err := testnet.GetFreePort()
	require.NoError(t, err)
	healthPort, err := testnet.GetFreePort()
	require.NoError(t, err)
	args, flags := os.Args, pflag.CommandLine
	t.Cleanup(func() { os.Args, pflag.CommandLine = args, flags })
	os.Args = []string{"epp-objective", "--config-file=" + cfgFile, fmt.Sprintf("--grpc-port=%d", port),
		fmt.Sprintf("--grpc-health-port=%d", healthPort), "--health-checking", "--metrics-port=0",
		"--secure-serving=false", "--enable-pprof=false", "--tracing=false", "--refresh-metrics-interval=50ms",
		"--zap-log-level=error", "--drain-timeout=1s"}
	pflag.CommandLine = pflag.NewFlagSet(os.Args[0], pflag.ContinueOnError)
	plugins.RegisterAll()
	ctx, stop := context.WithCancel(t.Context())
	earlyExit := make(chan error, 1)
	done := make(chan struct{})
	go func() {
		defer close(done)
		earlyExit <- runner.NewRunner().WithExecutableName("epp-objective").Run(ctx)
	}()
	t.Cleanup(func() {
		stop()
		select {
		case <-done:
			select {
			case err := <-earlyExit:
				require.NoError(t, err)
			default:
			}
		case <-time.After(10 * time.Second):
			t.Error("runner failed to stop")
		}
	})
	stream, conn := client.ExtProcServerClient(ctx, t, port, logr.Discard(), earlyExit)
	require.NoError(t, stream.CloseSend())
	hc, err := grpc.NewClient(fmt.Sprintf("127.0.0.1:%d", healthPort), grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	t.Cleanup(func() { hc.Close() })
	require.Eventually(t, func() bool {
		c, cancel := context.WithTimeout(ctx, time.Second)
		defer cancel()
		res, err := health.NewHealthClient(hc).Check(c, &health.HealthCheckRequest{Service: runner.ReadinessCheckService})
		if err != nil || res.GetStatus() != health.HealthCheckResponse_SERVING {
			return false
		}
		for i := range scrapes {
			if scrapes[i].Load() == 0 {
				return false
			}
		}
		return true
	}, 10*time.Second, 50*time.Millisecond)
	t.Log("mixed config ready, gRPC readiness SERVING, all four /metrics scraped")

	send := func(class, prompt string) result {
		t.Helper()
		return request(t, conn, backends, class, prompt)
	}
	for _, tc := range []struct {
		class        string
		length, want int
	}{
		{"chat", 20, -10}, {"batch", 20, 10}, {"", 20, -10}, {"", 4000, 0}, {"", 10000, 10},
	} {
		r := send(tc.class, strings.Repeat("x", tc.length))
		require.Equal(t, 200, r.status)
		require.Equal(t, tc.want, r.priority)
		t.Logf("idle class=%q promptBytes=%d clientPriority=-999 forwardedPriority=%d HTTP=%d", tc.class, tc.length, r.priority, r.status)
	}
	prefix := strings.Repeat("stable shared prefix for this conversation ", 128)
	var dest string
	for i := range 8 {
		r := send("chat", fmt.Sprintf("%s question %d", prefix, i))
		require.Equal(t, 200, r.status)
		if i == 0 {
			dest = r.endpoint
		}
		require.Equal(t, dest, r.endpoint, "same prefix, request %d", i+1)
	}
	t.Logf("idle prefix affinity: 8/8 -> %s", dest)
	overloaded.Store(true)
	var batch result
	for deadline := time.Now().Add(10 * time.Second); time.Now().Before(deadline); {
		batch = send("batch", "shed me")
		if batch.status == 429 {
			break
		}
		require.Equal(t, 200, batch.status)
		time.Sleep(50 * time.Millisecond)
	}
	require.Equal(t, 429, batch.status)
	require.Equal(t, "rejected-saturated", batch.reason)
	t.Logf("KV=0.78 batch HTTP=%d reason=%s", batch.status, batch.reason)
	inferred := send("", strings.Repeat("x", 10000))
	require.Equal(t, 429, inferred.status)
	require.Equal(t, "rejected-saturated", inferred.reason)
	for _, tc := range []struct {
		class string
		want  int
	}{{"chat", -10}, {"agent", 0}} {
		r := send(tc.class, "serve me")
		require.Equal(t, 200, r.status)
		require.Equal(t, tc.want, r.priority)
		t.Logf("KV=0.78 %s HTTP=%d forwardedPriority=%d", tc.class, r.status, r.priority)
	}
}

type result struct {
	status, priority int
	endpoint, reason string
}

func header(values []*core.HeaderValueOption, key string) string {
	for _, h := range values {
		if h.GetHeader().GetKey() == key {
			if raw := h.GetHeader().GetRawValue(); len(raw) > 0 {
				return string(raw)
			}
			return h.GetHeader().GetValue()
		}
	}
	return ""
}

func request(t *testing.T, conn *grpc.ClientConn, backends map[string]bool, class, prompt string) result {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	s, err := proc.NewExternalProcessorClient(conn).Process(ctx)
	require.NoError(t, err)
	headers := map[string]string{":method": "POST", ":path": chatPath, "content-type": "application/json"}
	if class != "" {
		headers["x-request-class"] = class
	}
	body, err := json.Marshal(map[string]any{
		"model": "qwen", "priority": -999,
		"messages": []map[string]string{{"role": "user", "content": prompt}},
	})
	require.NoError(t, err)
	for _, msg := range client.ReqRaw(headers, string(body)) {
		require.NoError(t, s.Send(msg))
	}
	first, err := s.Recv()
	require.NoError(t, err)
	if reject := first.GetImmediateResponse(); reject != nil {
		return result{status: int(reject.GetStatus().GetCode()), reason: header(reject.GetHeaders().GetSetHeaders(), "x-llm-d-request-dropped-reason")}
	}
	endpoint := header(first.GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders(), metadata.DestinationEndpointKey)
	require.Contains(t, backends, endpoint)
	second, err := s.Recv()
	require.NoError(t, err)
	wire := second.GetRequestBody().GetResponse().GetBodyMutation().GetStreamedResponse().GetBody()
	var parsed struct {
		Priority *int `json:"priority"`
	}
	require.NoError(t, json.Unmarshal(wire, &parsed))
	require.NotNil(t, parsed.Priority)
	// Act as Envoy for the response half so the real prefix producer commits the completed request.
	post, err := http.NewRequestWithContext(ctx, "POST", "http://"+endpoint+chatPath, bytes.NewReader(wire))
	require.NoError(t, err)
	post.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(post)
	require.NoError(t, err)
	defer resp.Body.Close()
	reply, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	responseHeaders := &core.HeaderMap{Headers: []*core.HeaderValue{
		{Key: ":status", Value: fmt.Sprint(resp.StatusCode)},
		{Key: "content-type", Value: resp.Header.Get("Content-Type")},
	}}
	require.NoError(t, s.Send(&proc.ProcessingRequest{
		Request: &proc.ProcessingRequest_ResponseHeaders{ResponseHeaders: &proc.HttpHeaders{Headers: responseHeaders}},
	}))
	require.NoError(t, s.Send(&proc.ProcessingRequest{
		Request: &proc.ProcessingRequest_ResponseBody{ResponseBody: &proc.HttpBody{Body: reply, EndOfStream: true}},
	}))
	for range 2 {
		_, err := s.Recv()
		require.NoError(t, err)
	}
	require.NoError(t, s.CloseSend())
	return result{status: resp.StatusCode, priority: *parsed.Priority, endpoint: endpoint}
}
