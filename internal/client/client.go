package client

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

// ServerInfo describes discovered capabilities and metadata of the target inference server.
type ServerInfo struct {
	Endpoint            string   `json:"endpoint"`
	Model               string   `json:"model"`
	AvailableModels     []string `json:"available_models"`
	ServerHeader        string   `json:"server_header"`
	MaxContextTokens    int      `json:"max_context_tokens"`
	TotalSlots          int      `json:"total_slots"`
	TokenizerCalibrated bool     `json:"tokenizer_calibrated"`
	CharsPerToken       float64  `json:"chars_per_token"`
}

// ChatRequest configures a single streaming chat completion call.
type ChatRequest struct {
	Model        string
	SystemPrompt string
	UserPrompt   string
	MaxTokens    int
	Temperature  float64
}

// Client communicates with a local OpenAI-compatible LLM inference server.
type Client struct {
	endpoint   string
	apiKey     string
	httpClient *http.Client
}

// New constructs an HTTP client tuned for streaming SSE and long-prefill inference workloads.
func New(endpoint string, apiKey string, maxConns int) *Client {
	if maxConns < 4 {
		maxConns = 4
	}
	transport := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   15 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:        maxConns + 4,
		MaxIdleConnsPerHost: maxConns + 4,
		MaxConnsPerHost:     maxConns + 4,
		IdleConnTimeout:     90 * time.Second,
		// Disable compression so SSE token chunks are never buffered by gzip.
		DisableCompression: true,
		// Do not set ResponseHeaderTimeout: 256K/1M prefills may take minutes before first header/chunk.
		// Request lifetimes are strictly bounded by per-request context.WithTimeout.
	}
	return &Client{
		endpoint: strings.TrimRight(endpoint, "/"),
		apiKey:   apiKey,
		httpClient: &http.Client{
			Transport: transport,
			Timeout:   0,
		},
	}
}

func (c *Client) chatCompletionsURL() string {
	if strings.HasSuffix(c.endpoint, "/v1") {
		return c.endpoint + "/chat/completions"
	}
	return c.endpoint + "/v1/chat/completions"
}

func (c *Client) modelsURL() string {
	if strings.HasSuffix(c.endpoint, "/v1") {
		return c.endpoint + "/models"
	}
	return c.endpoint + "/v1/models"
}

func (c *Client) rootURL() string {
	return strings.TrimSuffix(c.endpoint, "/v1")
}

func (c *Client) applyHeaders(req *http.Request, acceptSSE bool) {
	req.Header.Set("Content-Type", "application/json")
	if acceptSSE {
		req.Header.Set("Accept", "text/event-stream")
		req.Header.Set("Cache-Control", "no-cache")
	} else {
		req.Header.Set("Accept", "application/json")
	}
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
}

type modelsResponse struct {
	Data []struct {
		ID          string `json:"id"`
		MaxModelLen int    `json:"max_model_len"`
		Meta        *struct {
			NCtxTrain int `json:"n_ctx_train"`
		} `json:"meta"`
	} `json:"data"`
}

type llamaPropsResponse struct {
	TotalSlots                int `json:"total_slots"`
	DefaultGenerationSettings struct {
		NCtx int `json:"n_ctx"`
	} `json:"default_generation_settings"`
}

type tokenizeResponse struct {
	Tokens []json.RawMessage `json:"tokens"`
}

// Probe checks server reachability, auto-discovers the active model, queries optional
// llama.cpp /props metadata, and optionally calibrates characters-per-token via /tokenize.
func (c *Client) Probe(ctx context.Context, requestedModel string, calibrationSample string) (*ServerInfo, error) {
	info := &ServerInfo{
		Endpoint:      c.endpoint,
		CharsPerToken: 4.0,
	}

	probeCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(probeCtx, http.MethodGet, c.modelsURL(), nil)
	if err != nil {
		return nil, err
	}
	c.applyHeaders(req, false)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to reach %s: %w", c.modelsURL(), err)
	}
	defer resp.Body.Close()

	info.ServerHeader = resp.Header.Get("Server")
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 2*1024*1024))

	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		var mr modelsResponse
		if err := json.Unmarshal(body, &mr); err == nil {
			for _, m := range mr.Data {
				if m.ID != "" {
					info.AvailableModels = append(info.AvailableModels, m.ID)
				}
				if requestedModel == "" || m.ID == requestedModel {
					if m.MaxModelLen > 0 && info.MaxContextTokens == 0 {
						info.MaxContextTokens = m.MaxModelLen
					} else if m.Meta != nil && m.Meta.NCtxTrain > 0 && info.MaxContextTokens == 0 {
						info.MaxContextTokens = m.Meta.NCtxTrain
					}
				}
			}
		}
	} else if requestedModel == "" {
		return nil, fmt.Errorf("GET %s returned HTTP %d: %s", c.modelsURL(), resp.StatusCode, truncateBody(string(body), 240))
	}

	if requestedModel != "" {
		info.Model = requestedModel
	} else if len(info.AvailableModels) > 0 {
		info.Model = info.AvailableModels[0]
	} else {
		return nil, fmt.Errorf("no models reported by %s; specify --model explicitly", c.modelsURL())
	}

	// Best-effort llama.cpp /props probe for exact runtime n_ctx and slot count.
	c.probeProps(ctx, info)

	// Best-effort llama.cpp /tokenize probe for exact prompt sizing.
	if calibrationSample != "" {
		c.probeTokenizer(ctx, calibrationSample, info)
	}

	return info, nil
}

func (c *Client) probeProps(ctx context.Context, info *ServerInfo) {
	pCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(pCtx, http.MethodGet, c.rootURL()+"/props", nil)
	if err != nil {
		return
	}
	c.applyHeaders(req, false)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 512*1024))
	if err != nil {
		return
	}
	var pr llamaPropsResponse
	if err := json.Unmarshal(body, &pr); err == nil {
		if pr.DefaultGenerationSettings.NCtx > 0 {
			info.MaxContextTokens = pr.DefaultGenerationSettings.NCtx
		}
		if pr.TotalSlots > 0 {
			info.TotalSlots = pr.TotalSlots
		}
	}
}

func (c *Client) probeTokenizer(ctx context.Context, sample string, info *ServerInfo) {
	tCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	payload, err := json.Marshal(map[string]string{"content": sample})
	if err != nil {
		return
	}
	req, err := http.NewRequestWithContext(tCtx, http.MethodPost, c.rootURL()+"/tokenize", bytes.NewReader(payload))
	if err != nil {
		return
	}
	c.applyHeaders(req, false)

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1024*1024))
	if err != nil {
		return
	}
	var tr tokenizeResponse
	if err := json.Unmarshal(body, &tr); err == nil && len(tr.Tokens) >= 20 {
		ratio := float64(len(sample)) / float64(len(tr.Tokens))
		if ratio >= 1.5 && ratio <= 8.0 {
			info.CharsPerToken = ratio
			info.TokenizerCalibrated = true
		}
	}
}

type chatCompletionBody struct {
	Model         string         `json:"model"`
	Messages      []chatMessage  `json:"messages"`
	MaxTokens     int            `json:"max_tokens"`
	Temperature   float64        `json:"temperature"`
	Stream        bool           `json:"stream"`
	StreamOptions *streamOptions `json:"stream_options,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// StreamChatCompletion sends a streaming chat completion request and returns measured timing metrics.
func (c *Client) StreamChatCompletion(ctx context.Context, req ChatRequest) StreamMetrics {
	res := c.doStreamChat(ctx, req, true)
	// Fallback for strict older OpenAI-compatible servers that reject stream_options.
	if res.HTTPStatus == http.StatusBadRequest && strings.Contains(strings.ToLower(res.Error), "stream_options") {
		return c.doStreamChat(ctx, req, false)
	}
	return res
}

func (c *Client) doStreamChat(ctx context.Context, req ChatRequest, includeUsage bool) StreamMetrics {
	msgs := make([]chatMessage, 0, 2)
	if req.SystemPrompt != "" {
		msgs = append(msgs, chatMessage{Role: "system", Content: req.SystemPrompt})
	}
	msgs = append(msgs, chatMessage{Role: "user", Content: req.UserPrompt})

	payload := chatCompletionBody{
		Model:       req.Model,
		Messages:    msgs,
		MaxTokens:   req.MaxTokens,
		Temperature: req.Temperature,
		Stream:      true,
	}
	if includeUsage {
		payload.StreamOptions = &streamOptions{IncludeUsage: true}
	}

	raw, err := json.Marshal(payload)
	if err != nil {
		return StreamMetrics{Error: fmt.Sprintf("marshal request: %v", err)}
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.chatCompletionsURL(), bytes.NewReader(raw))
	if err != nil {
		return StreamMetrics{Error: fmt.Sprintf("build request: %v", err)}
	}
	c.applyHeaders(httpReq, true)

	tStart := time.Now()
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return StreamMetrics{
			E2E:   time.Since(tStart),
			Error: err.Error(),
		}
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		msg := extractErrorMessage(errBody, resp.Status)
		return StreamMetrics{
			E2E:                 time.Since(tStart),
			HTTPStatus:          resp.StatusCode,
			Error:               msg,
			IsContextLimitError: DetectContextLimitError(resp.StatusCode, msg+" "+string(errBody)),
		}
	}

	metrics := ParseSSEStream(resp.Body, tStart, time.Now)
	metrics.HTTPStatus = resp.StatusCode
	return metrics
}

func extractErrorMessage(body []byte, fallbackStatus string) string {
	var envelope struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
		Detail string `json:"detail"`
	}
	if err := json.Unmarshal(body, &envelope); err == nil {
		if envelope.Error.Message != "" {
			return truncateBody(envelope.Error.Message, 320)
		}
		if envelope.Detail != "" {
			return truncateBody(envelope.Detail, 320)
		}
	}
	trimmed := strings.TrimSpace(string(body))
	if trimmed != "" {
		return truncateBody(trimmed, 320)
	}
	return fallbackStatus
}

func truncateBody(s string, max int) string {
	s = strings.TrimSpace(s)
	if len(s) <= max {
		return s
	}
	return s[:max] + "..."
}
