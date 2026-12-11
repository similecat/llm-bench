package prompt

import (
	"math"
	"strings"
	"testing"
)

func TestGeneratorSizingAndAntiCache(t *testing.T) {
	gen := NewGenerator(false, 4.0)

	targets := []int{4096, 16384, 65536}
	for _, target := range targets {
		sys, user, est := gen.Build(target, 256, 1)
		if sys == "" || user == "" {
			t.Fatalf("empty prompt for target %d", target)
		}
		diff := math.Abs(float64(est-target)) / float64(target)
		if diff > 0.05 {
			t.Errorf("target %d: estimated %d differs by %.2f%%", target, est, diff*100)
		}
	}

	_, u1, _ := gen.Build(4096, 128, 1)
	_, u2, _ := gen.Build(4096, 128, 2)
	if u1[:120] == u2[:120] {
		t.Errorf("expected unique prefixes when allowCache=false")
	}

	cachedGen := NewGenerator(true, 4.0)
	_, c1, _ := cachedGen.Build(4096, 128, 1)
	_, c2, _ := cachedGen.Build(4096, 128, 2)
	if c1 != c2 {
		t.Errorf("expected identical prompts when allowCache=true")
	}
}

func TestGenerator1MTokenPrompt(t *testing.T) {
	gen := NewGenerator(false, 4.0)
	_, user, est := gen.Build(1048576, 256, 7)
	if len(user) < 3_500_000 {
		t.Fatalf("expected ~4MB user prompt for 1M tokens, got %d bytes", len(user))
	}
	diff := math.Abs(float64(est-1048576)) / 1048576.0
	if diff > 0.02 {
		t.Errorf("1M prompt estimated %d tokens (diff %.2f%%)", est, diff*100)
	}
	if !strings.Contains(user, "Task: Write a comprehensive") {
		t.Errorf("missing closing task instruction")
	}
}
