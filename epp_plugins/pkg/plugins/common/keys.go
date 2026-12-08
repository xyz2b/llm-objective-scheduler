package common

import (
	"strings"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

var RequestClassKey = fwkplugin.NewDataKey("objective-request-class", "")

const DefaultClassHeader = "x-request-class"

func HeaderClass(headers map[string]string, name string) string {
	value, ok := metadata.GetLowerCaseHeaderValue(headers, name)
	if !ok {
		// ext_proc normalizes keys; in-memory requests can retain HTTP header casing.
		for key, v := range headers {
			if strings.EqualFold(key, name) {
				value = v
				break
			}
		}
	}
	return strings.ToLower(strings.TrimSpace(value))
}
