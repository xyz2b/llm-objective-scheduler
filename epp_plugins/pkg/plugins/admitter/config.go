package admitter

import (
	"encoding/json"
	"fmt"
	"strings"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

type ShedRule struct {
	Class                          string   `json:"class"`
	MaxPriority                    int      `json:"maxPriority"`
	KVUsageThreshold               *float64 `json:"kvUsageThreshold,omitempty"`
	WaitingQueueThreshold          *float64 `json:"waitingQueueThreshold,omitempty"`
	ConcurrencySaturationThreshold *float64 `json:"concurrencySaturationThreshold,omitempty"`
}

type Config struct {
	MaxEndpoints          *int       `json:"maxEndpoints,omitempty"`
	SaturationDetectorRef string     `json:"saturationDetectorRef" pluginRef:""`
	Rules                 []ShedRule `json:"rules"`
}

func ConfigParser(raw *json.Decoder, _ fwkplugin.Handle) (any, error) {
	var cfg Config
	if raw != nil {
		if err := raw.Decode(&cfg); err != nil {
			return nil, err
		}
	}
	if strings.TrimSpace(cfg.SaturationDetectorRef) == "" {
		return nil, fmt.Errorf("saturationDetectorRef is required")
	}
	if cfg.MaxEndpoints != nil && *cfg.MaxEndpoints < 1 {
		return nil, fmt.Errorf("maxEndpoints must be positive")
	}
	for i, r := range cfg.Rules {
		switch {
		case strings.TrimSpace(r.Class) == "":
			return nil, fmt.Errorf("rules[%d].class is required", i)
		case r.KVUsageThreshold != nil && (*r.KVUsageThreshold <= 0 || *r.KVUsageThreshold > 1):
			return nil, fmt.Errorf("rules[%d].kvUsageThreshold must be in (0, 1]", i)
		case r.WaitingQueueThreshold != nil && *r.WaitingQueueThreshold < 0:
			return nil, fmt.Errorf("rules[%d].waitingQueueThreshold must be >= 0", i)
		case r.ConcurrencySaturationThreshold != nil && *r.ConcurrencySaturationThreshold <= 0:
			return nil, fmt.Errorf("rules[%d].concurrencySaturationThreshold must be > 0", i)
		}
	}
	return &cfg, nil
}
