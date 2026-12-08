package classifier

import (
	"context"
	"encoding/json"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"

	"llm-objective-scheduler/epp_plugins/pkg/plugins/common"
)

const PluginType = "objective-classifier"

var _ fwkrh.RequestHeaderProcessor = &Plugin{}
var _ fwkplugin.ProducerPlugin = &Plugin{}

type Plugin struct {
	name fwkplugin.TypedName
	cfg  Config
}

func Factory(name string, raw *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	cfg, err := parseConfig(raw)
	if err != nil {
		return nil, err
	}
	return &Plugin{fwkplugin.TypedName{Type: PluginType, Name: name}, cfg}, nil
}

func (p *Plugin) TypedName() fwkplugin.TypedName { return p.name }

func (p *Plugin) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{fwkrh.PriorityKey: 0, common.RequestClassKey: ""}
}

func (p *Plugin) RequestHeader(_ context.Context, req *fwksched.InferenceRequest) error {
	if req == nil {
		return nil
	}
	class := common.HeaderClass(req.Headers, p.cfg.ClassHeader)
	if _, known := p.cfg.ClassPriorities[class]; !known || class == "" {
		tokens := inputBytes(req) / fwkrequest.BytesPerToken
		_, chat := p.cfg.ClassPriorities["chat"]
		_, batch := p.cfg.ClassPriorities["batch"]
		switch {
		case chat && tokens <= p.cfg.TokenThresholds.ShortMaxInputTokens:
			class = "chat"
		case batch && tokens >= p.cfg.TokenThresholds.LongMinInputTokens:
			class = "batch"
		default:
			class = p.cfg.DefaultClass
		}
	}
	req.PutAttribute(fwkrh.PriorityKey, p.cfg.ClassPriorities[class])
	req.PutAttribute(common.RequestClassKey, class)
	return nil
}

func inputBytes(req *fwksched.InferenceRequest) int {
	if req.RequestSizeBytes != 0 || req.Body == nil {
		return req.RequestSizeBytes
	}
	// Without a wire size, count only UTF-8 prompt/message text, excluding JSON overhead.
	n := 0
	if comp := req.Body.Completions; comp != nil {
		n += len(comp.Prompt.Raw)
		for _, prompt := range comp.Prompt.Strings {
			n += len(prompt)
		}
	}
	if chat := req.Body.ChatCompletions; chat != nil {
		for _, msg := range chat.Messages {
			n += len(msg.Content.Raw)
			for _, block := range msg.Content.Structured {
				if block.Type == "text" {
					n += len(block.Text)
				}
			}
		}
	}
	return n
}
