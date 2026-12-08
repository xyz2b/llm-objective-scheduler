package admitter

import (
	"context"
	"encoding/json"
	"fmt"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"

	"llm-objective-scheduler/epp_plugins/pkg/plugins/common"
)

const PluginType = "objective-slo-admitter"

var _ fwkrh.Admitter = &Plugin{}
var _ fwkplugin.ConsumerPlugin = &Plugin{}

type Plugin struct {
	name     fwkplugin.TypedName
	cfg      *Config
	detector flowcontrol.SaturationDetector
}

func Factory(name string, raw *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	value, err := ConfigParser(raw, handle)
	if err != nil {
		return nil, err
	}
	cfg := value.(*Config)
	if handle == nil {
		return nil, fmt.Errorf("plugin handle required to resolve %q", cfg.SaturationDetectorRef)
	}
	det, ok := handle.Plugin(cfg.SaturationDetectorRef).(flowcontrol.SaturationDetector)
	if !ok {
		return nil, fmt.Errorf("saturationDetectorRef %q must resolve to a SaturationDetector", cfg.SaturationDetectorRef)
	}
	return &Plugin{fwkplugin.TypedName{Type: PluginType, Name: name}, cfg, det}, nil
}

func (p *Plugin) TypedName() fwkplugin.TypedName { return p.name }

func (p *Plugin) Consumes() fwkplugin.DataDependencies {
	deps := fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{},
		Optional: map[fwkplugin.DataKey]any{
			common.RequestClassKey: "",
			attrmetrics.ScalarMetricDataKey(extractormetrics.KVCacheUsagePercentKey): attrmetrics.ScalarMetricValue(0),
			attrmetrics.ScalarMetricDataKey(extractormetrics.WaitingQueueSizeKey):    attrmetrics.ScalarMetricValue(0),
		},
	}
	mergeDetectorDeps(&deps, p.detector, map[flowcontrol.SaturationDetector]bool{})
	return deps
}

func mergeDetectorDeps(deps *fwkplugin.DataDependencies, det flowcontrol.SaturationDetector, seen map[flowcontrol.SaturationDetector]bool) {
	if det == nil || seen[det] {
		return
	}
	seen[det] = true
	if composite, ok := det.(interface {
		ChildDetectors() []flowcontrol.SaturationDetector
	}); ok {
		for _, child := range composite.ChildDetectors() {
			mergeDetectorDeps(deps, child, seen)
		}
	}
	if consumer, ok := det.(fwkplugin.ConsumerPlugin); ok {
		data := consumer.Consumes()
		for key, value := range data.Required {
			deps.Required[key] = value
			delete(deps.Optional, key)
		}
		for key, value := range data.Optional {
			if _, required := deps.Required[key]; !required {
				deps.Optional[key] = value
			}
		}
	}
}

// The detector reads the same scoped attributes as its calling admitter.
type detectorEndpoint struct{ fwksched.Endpoint }

func (e detectorEndpoint) GetAttributes() fwkdl.AttributeMap    { return e.Endpoint }
func (detectorEndpoint) UpdateMetadata(*fwkdl.EndpointMetadata) {}
func (detectorEndpoint) UpdateMetrics(*fwkdl.Metrics)           {}

func (p *Plugin) Admit(ctx context.Context, req *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	if req == nil || len(endpoints) == 0 || len(p.cfg.Rules) == 0 {
		return nil
	}
	class, ok := fwksched.ReadRequestAttribute[string](req, common.RequestClassKey)
	if !ok {
		class = common.HeaderClass(req.Headers, common.DefaultClassHeader)
	}
	pool := make([]fwkdl.Endpoint, 0, len(endpoints))
	var kv, waiting float64
	updated := 0
	for _, ep := range endpoints {
		if ep == nil {
			continue
		}
		pool = append(pool, detectorEndpoint{ep})
		if m := ep.GetMetrics(); m.Updated() {
			kv += m.KVCacheUsagePercent
			waiting += float64(m.WaitingQueueSize)
			updated++
		}
	}
	if len(pool) == 0 || (p.cfg.MaxEndpoints != nil && len(pool) > *p.cfg.MaxEndpoints) {
		return nil
	}
	if updated > 0 {
		kv /= float64(updated)
		waiting /= float64(updated)
	}
	saturation := p.detector.Saturation(ctx, pool)
	for _, r := range p.cfg.Rules {
		if class != r.Class || req.Objectives.Priority > r.MaxPriority {
			continue
		}
		if (updated > 0 && reached(kv, r.KVUsageThreshold)) ||
			(updated > 0 && reached(waiting, r.WaitingQueueThreshold)) ||
			reached(saturation, r.ConcurrencySaturationThreshold) {
			return errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "pool saturated, request rejected",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			}
		}
	}
	return nil
}

func reached(value float64, threshold *float64) bool { return threshold != nil && value >= *threshold }
