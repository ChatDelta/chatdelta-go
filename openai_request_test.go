package chatdelta

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestOpenAIRequest_ReasoningModelOmitsSamplingParams(t *testing.T) {
	temp, topP, maxTokens := 0.7, 0.9, 500
	config := &ClientConfig{Temperature: &temp, TopP: &topP, MaxTokens: &maxTokens}

	client, err := NewOpenAIClient("key", "gpt-6-luna", config)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := json.Marshal(client.newRequest(nil, false))
	got := string(body)
	for _, field := range []string{`"temperature"`, `"top_p"`, `"max_tokens"`} {
		if strings.Contains(got, field) {
			t.Errorf("request for gpt-6-luna should not include %s: %s", field, got)
		}
	}
	if !strings.Contains(got, `"max_completion_tokens":500`) {
		t.Errorf("request should set max_completion_tokens: %s", got)
	}
}

func TestOpenAIRequest_OlderModelKeepsSamplingParams(t *testing.T) {
	temp := 0.7
	client, err := NewOpenAIClient("key", "gpt-4.1", &ClientConfig{Temperature: &temp})
	if err != nil {
		t.Fatal(err)
	}
	body, _ := json.Marshal(client.newRequest(nil, false))
	if !strings.Contains(string(body), `"temperature":0.7`) {
		t.Errorf("request for gpt-4.1 should keep temperature: %s", body)
	}
}
