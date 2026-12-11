package config

import (
	"bytes"
	"testing"
)

func TestParseFlagsDefaults(t *testing.T) {
	var buf bytes.Buffer
	cfg, err := ParseFlags(nil, &buf)
	if err != nil {
		t.Fatalf("ParseFlags default failed: %v", err)
	}
	if cfg.Endpoint != "http://127.0.0.1:8080" {
		t.Errorf("got endpoint %q, want http://127.0.0.1:8080", cfg.Endpoint)
	}
	wantTokens := []int{4096, 16384, 65536, 262144, 1048576}
	wantLabels := []string{"4K", "16K", "64K", "256K", "1M"}
	wantCats := []string{"Short", "Medium", "Medium", "Long", "Long"}
	if len(cfg.Contexts) != len(wantTokens) {
		t.Fatalf("got %d contexts, want %d", len(cfg.Contexts), len(wantTokens))
	}
	for i := range wantTokens {
		if cfg.Contexts[i].TargetTokens != wantTokens[i] ||
			cfg.Contexts[i].Label != wantLabels[i] ||
			cfg.Contexts[i].Category != wantCats[i] {
			t.Errorf("context[%d] = %+v, want tokens=%d label=%s cat=%s",
				i, cfg.Contexts[i], wantTokens[i], wantLabels[i], wantCats[i])
		}
	}
	if len(cfg.Concurrency) != 1 || cfg.Concurrency[0] != 1 {
		t.Errorf("got concurrency %v, want [1]", cfg.Concurrency)
	}
	if cfg.MaxTokens != 256 || cfg.Iterations != 3 || cfg.Warmup != 1 {
		t.Errorf("unexpected numeric defaults: maxTokens=%d iterations=%d warmup=%d",
			cfg.MaxTokens, cfg.Iterations, cfg.Warmup)
	}
}

func TestParseContextsAndConcurrency(t *testing.T) {
	tiers, err := ParseContexts("512, 4k, 1.5k, 1M, 4K")
	if err != nil {
		t.Fatalf("ParseContexts failed: %v", err)
	}
	if len(tiers) != 4 {
		t.Fatalf("expected 4 deduplicated tiers, got %d: %+v", len(tiers), tiers)
	}
	if tiers[2].TargetTokens != 1536 || tiers[2].Label != "1.5K" {
		t.Errorf("unexpected 1.5k tier: %+v", tiers[2])
	}

	conc, err := ParseConcurrency("1, 2, 4, 2, 8")
	if err != nil {
		t.Fatalf("ParseConcurrency failed: %v", err)
	}
	if len(conc) != 4 || conc[0] != 1 || conc[3] != 8 {
		t.Errorf("unexpected concurrency: %v", conc)
	}
}

func TestNormalizeEndpoint(t *testing.T) {
	cases := []struct {
		in      string
		want    string
		wantErr bool
	}{
		{"http://127.0.0.1:8080/", "http://127.0.0.1:8080", false},
		{"127.0.0.1:11434/v1/", "http://127.0.0.1:11434/v1", false},
		{"https://localhost:8443/api/", "https://localhost:8443/api", false},
		{"ftp://localhost:8080", "", true},
		{"", "", true},
	}
	for _, tc := range cases {
		got, err := NormalizeEndpoint(tc.in)
		if (err != nil) != tc.wantErr {
			t.Errorf("NormalizeEndpoint(%q) err=%v, wantErr=%v", tc.in, err, tc.wantErr)
			continue
		}
		if got != tc.want {
			t.Errorf("NormalizeEndpoint(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}
