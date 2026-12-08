package admitter

import (
	"testing"
	"time"

	"github.com/go-logr/logr"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	dl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwk "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	sched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attr "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/stretchr/testify/require"

	"llm-objective-scheduler/epp_plugins/pkg/plugins/common"
)

const config = `{"saturationDetectorRef":"det","rules":[{"class":"batch","maxPriority":-1,"kvUsageThreshold":0.7,"waitingQueueThreshold":4,"concurrencySaturationThreshold":0.75}]}`

func newTestPlugin(t *testing.T) *Plugin {
	t.Helper()
	h := fwk.NewEppHandle(t.Context(), nil)
	det, err := concurrency.ConcurrencyDetectorFactory("det", fwk.StrictDecoder([]byte(`{"maxConcurrency":4,"concurrencyMode":"requests"}`)), h)
	require.NoError(t, err)
	h.AddPlugin("det", det)
	p, err := Factory("shed", fwk.StrictDecoder([]byte(config)), h)
	require.NoError(t, err)
	return p.(*Plugin)
}

func endpoint(kv float64, waiting int, inFlight int64, updated bool) sched.Endpoint {
	m := &dl.Metrics{KVCacheUsagePercent: kv, WaitingQueueSize: waiting}
	if updated {
		m.UpdateTime = time.Now()
	}
	ep := sched.NewEndpoint(&dl.EndpointMetadata{}, m, nil)
	ep.Put(attr.InFlightLoadDataKey, &attr.InFlightLoad{Requests: inFlight})
	return ep
}

func TestShedRules(t *testing.T) {
	p := newTestPlugin(t)
	require.Contains(t, p.Consumes().Required, attr.InFlightLoadDataKey)
	for _, tc := range []struct {
		name      string
		endpoints []sched.Endpoint
		shed      bool
	}{
		{"KV inclusive", []sched.Endpoint{endpoint(.7, 0, 0, true), endpoint(0, 0, 0, false)}, true},
		{"waiting inclusive", []sched.Endpoint{endpoint(0, 2, 0, true), endpoint(0, 6, 0, true)}, true},
		{"concurrency inclusive before first scrape", []sched.Endpoint{endpoint(0, 0, 3, false)}, true},
		{"average below threshold", []sched.Endpoint{endpoint(1, 7, 4, true), endpoint(0, 0, 0, true)}, false},
		{"cold metrics", []sched.Endpoint{endpoint(1, 10, 0, false)}, false},
		{"empty pool", nil, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, c := range []struct {
				class    string
				priority int
				attr     bool
			}{
				{"chat", 10, true}, {"agent", 0, true},
				{"chat", -10, true}, // The attribute overrides the conflicting batch header.
				{"batch", 0, true}, {"batch", -1, true}, {"batch", -10, true}, {"batch", -10, false},
			} {
				req := &sched.InferenceRequest{Objectives: sched.RequestObjectives{Priority: c.priority}, Headers: map[string]string{"x-request-class": " BATCH "}}
				if c.attr {
					req.PutAttribute(common.RequestClassKey, c.class)
				}
				scoped, eps, v := datalayer.ScopeInvocation(logr.Discard(), "Admit", p, req, tc.endpoints)
				err := p.Admit(t.Context(), scoped, eps)
				require.NoError(t, v.Write())
				if tc.shed && c.class == "batch" && c.priority < 0 {
					var dropped errcommon.Error
					require.ErrorAs(t, err, &dropped)
					require.Equal(t, errcommon.ResourceExhausted, dropped.Code)
					require.Equal(t, "pool saturated, request rejected", dropped.Msg)
					require.Equal(t, "rejected-saturated", dropped.Headers[errcommon.RequestDroppedReasonHeaderKey])
				} else {
					require.NoError(t, err)
				}
			}
		})
	}
	eps := []sched.Endpoint{endpoint(1, 10, 4, true)}
	require.NoError(t, p.Admit(t.Context(), nil, eps))
	p.cfg.Rules = nil
	require.NoError(t, p.Admit(t.Context(), &sched.InferenceRequest{}, eps))
}

func TestAdmitterConfig(t *testing.T) {
	for _, raw := range []string{
		`{}`, `{"saturationDetectorRef":"det","maxEndpoints":0}`, `{"saturationDetectorRef":" "}`, `{"saturationDetectorRef":"det","unknown":1}`,
		`{"saturationDetectorRef":"det","rules":[{"class":" "}]}`,
		`{"saturationDetectorRef":"det","rules":[{"class":"batch","typo":1}]}`,
		`{"saturationDetectorRef":"det","rules":[{"class":"batch","kvUsageThreshold":0}]}`,
		`{"saturationDetectorRef":"det","rules":[{"class":"batch","kvUsageThreshold":1.01}]}`,
		`{"saturationDetectorRef":"det","rules":[{"class":"batch","waitingQueueThreshold":-1}]}`,
		`{"saturationDetectorRef":"det","rules":[{"class":"batch","concurrencySaturationThreshold":0}]}`,
	} {
		_, err := ConfigParser(fwk.StrictDecoder([]byte(raw)), nil)
		require.Error(t, err, raw)
	}
	h := fwk.NewEppHandle(t.Context(), nil)
	_, err := Factory("test", fwk.StrictDecoder([]byte(config)), h)
	require.Error(t, err)
	h.AddPlugin("det", &Plugin{})
	_, err = Factory("test", fwk.StrictDecoder([]byte(config)), h)
	require.Error(t, err)
}

type composite struct {
	flowcontrol.SaturationDetector
	children []flowcontrol.SaturationDetector
}

func (c *composite) ChildDetectors() []flowcontrol.SaturationDetector { return c.children }

func TestChildDetectorDependencies(t *testing.T) {
	p := newTestPlugin(t)
	parent := &composite{SaturationDetector: p.detector}
	parent.children = []flowcontrol.SaturationDetector{parent, p.detector}
	p.detector = parent
	require.Contains(t, p.Consumes().Required, attr.InFlightLoadDataKey)
}
