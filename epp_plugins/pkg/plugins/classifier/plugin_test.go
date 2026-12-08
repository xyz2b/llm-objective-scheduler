package classifier

import (
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	body "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwk "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	rh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	sched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/stretchr/testify/require"

	"llm-objective-scheduler/epp_plugins/pkg/plugins/common"
)

func TestClassification(t *testing.T) {
	const bpt = body.BytesPerToken
	p, err := Factory("test", nil, nil)
	require.NoError(t, err)
	c := p.(*Plugin)
	require.NoError(t, c.RequestHeader(t.Context(), nil))
	longBody := &body.InferenceRequestBody{Completions: &body.CompletionsRequest{Prompt: body.Prompt{Raw: strings.Repeat("a", 2048*bpt)}}}
	chatBody := &body.InferenceRequestBody{ChatCompletions: &body.ChatCompletionsRequest{Messages: []body.Message{
		{Content: body.Content{Raw: strings.Repeat("é", 1000)}}, {Content: body.Content{Structured: []body.ContentBlock{{Type: "text", Text: strings.Repeat("b", 52)}}}},
	}}}
	for _, tc := range []struct {
		name, header string
		size         int
		body         *body.InferenceRequestBody
		class        string
		priority     int
	}{
		{"explicit overrides long", " ChAt ", 8192, nil, "chat", 10},
		{"short inclusive", "unknown", 512 * bpt, nil, "chat", 10},
		{"above short", "", 513 * bpt, nil, "agent", 0},
		{"below long", "", 2047 * bpt, nil, "agent", 0},
		{"long inclusive", "", 2048 * bpt, nil, "batch", -10},
		{"in-memory completion", "", 0, longBody, "batch", -10},
		{"in-memory structured chat UTF-8", "", 0, chatBody, "agent", 0},
		{"wire size wins", "", 4, longBody, "chat", 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := &sched.InferenceRequest{Body: tc.body, RequestSizeBytes: tc.size, Objectives: sched.RequestObjectives{Priority: 99}}
			if tc.header != "" {
				req.Headers = map[string]string{"X-Request-Class": tc.header}
			}
			scoped, violations := datalayer.ScopeRequest(logr.Discard(), "RequestHeader", c, req)
			require.NoError(t, c.RequestHeader(t.Context(), scoped))
			require.NoError(t, violations.Write())
			require.Equal(t, 99, scoped.Objectives.Priority)
			require.Equal(t, 99, req.Objectives.Priority)
			got, ok := sched.ReadRequestAttribute[string](req, common.RequestClassKey)
			require.True(t, ok)
			require.Equal(t, tc.class, got)
			priority, ok := sched.ReadRequestAttribute[int](req, rh.PriorityKey)
			require.True(t, ok)
			require.Equal(t, tc.priority, priority)
		})
	}
}

func TestClassifierConfig(t *testing.T) {
	for _, invalid := range []string{
		`{"extra":1}`, `{"tokenThresholds":{"extra":1}}`, `{"tokenThresholds":{"shortMaxInputTokens":2048}}`,
		`{"tokenThresholds":{"shortMaxInputTokens":-1}}`, `{"classPriorities":{}}`, `{"classPriorities":null}`,
		`{"classPriorities":{"chat":2}}`, `{"defaultClass":""}`,
	} {
		_, err := Factory("test", fwk.StrictDecoder([]byte(invalid)), nil)
		require.Error(t, err, invalid)
	}
	p, err := Factory("test", fwk.StrictDecoder([]byte(`{"classHeader":"X-Tier","defaultClass":"custom","classPriorities":{"custom":2,"gold":9}}`)), nil)
	require.NoError(t, err)
	for _, tc := range []struct {
		header     string
		size, want int
	}{{" GOLD ", 1, 9}, {"chat", 1, 2}, {"", 9000, 2}} {
		req := &sched.InferenceRequest{Headers: map[string]string{"x-tier": tc.header}, RequestSizeBytes: tc.size}
		require.NoError(t, p.(*Plugin).RequestHeader(t.Context(), req))
		got, ok := sched.ReadRequestAttribute[int](req, rh.PriorityKey)
		require.True(t, ok)
		require.Equal(t, tc.want, got)
	}
}
