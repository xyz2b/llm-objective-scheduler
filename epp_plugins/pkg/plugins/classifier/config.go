package classifier

import (
	"encoding/json"
	"fmt"
	"strings"

	"llm-objective-scheduler/epp_plugins/pkg/plugins/common"
)

type TokenThresholds struct {
	ShortMaxInputTokens int `json:"shortMaxInputTokens"`
	LongMinInputTokens  int `json:"longMinInputTokens"`
}

type Config struct {
	ClassHeader     string          `json:"classHeader"`
	DefaultClass    string          `json:"defaultClass"`
	ClassPriorities map[string]int  `json:"classPriorities"`
	TokenThresholds TokenThresholds `json:"tokenThresholds"`
}

func parseConfig(raw *json.Decoder) (Config, error) {
	cfg := Config{
		ClassHeader: common.DefaultClassHeader, DefaultClass: "agent",
		TokenThresholds: TokenThresholds{ShortMaxInputTokens: 512, LongMinInputTokens: 2048},
	}
	// A missing map gets defaults, an explicit null clears the pointer, and a supplied map replaces all defaults.
	wire := struct {
		*Config
		ClassPriorities *map[string]int `json:"classPriorities"`
	}{&cfg, &cfg.ClassPriorities}
	if raw != nil {
		if err := raw.Decode(&wire); err != nil {
			return cfg, err
		}
	}
	if wire.ClassPriorities == nil {
		return cfg, fmt.Errorf("classPriorities must be a nonempty map")
	}
	if cfg.ClassPriorities == nil {
		cfg.ClassPriorities = map[string]int{"chat": 10, "agent": 0, "batch": -10}
	}
	if _, ok := cfg.ClassPriorities[cfg.DefaultClass]; !ok || strings.TrimSpace(cfg.DefaultClass) == "" {
		return cfg, fmt.Errorf("defaultClass %q must be nonempty and present in classPriorities", cfg.DefaultClass)
	}
	if cfg.TokenThresholds.ShortMaxInputTokens < 0 || cfg.TokenThresholds.ShortMaxInputTokens >= cfg.TokenThresholds.LongMinInputTokens {
		return cfg, fmt.Errorf("expected 0 <= shortMaxInputTokens < longMinInputTokens")
	}
	return cfg, nil
}
