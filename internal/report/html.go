package report

import (
	"bytes"
	"embed"
	"encoding/json"
	"fmt"
	"html/template"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"

	"llm-bench/internal/metrics"
)

//go:embed templates/report.html
var templateFS embed.FS

var htmlTmpl = template.Must(
	template.New("report.html").Funcs(template.FuncMap{
		"fmtDuration":  formatMS,
		"fmtFloat1":    func(v float64) string { return fmt.Sprintf("%.1f", v) },
		"fmtFloat2":    func(v float64) string { return fmt.Sprintf("%.2f", v) },
		"fmtInt":       formatIntWithCommas,
		"fmtToks":      func(v float64) string { return formatIntWithCommas(int(math.Round(v))) },
		"fmtPct":       func(v float64) string { return fmt.Sprintf("%.1f%%", v) },
		"fmtScale":     func(v float64) string { return fmt.Sprintf("%.2fx", v) },
		"clampPct":     clampPct,
		"statusLabel":  statusLabel,
		"statusClass":  statusClass,
		"categoryPill": categoryClass,
		"joinInts":     joinInts,
		"joinStrings":  func(s []string) string { return strings.Join(s, ", ") },
		"hasServerTPS": hasAnyServerTimings,
		"hasScaling":   hasAnyScaling,
		"multiConc":    func(c []int) bool { return len(c) > 1 },
	}).ParseFS(templateFS, "templates/report.html"),
)

type htmlTemplateData struct {
	Report       *metrics.BenchmarkReport
	ReportJSON   template.JS
	HasServerTPS bool
	HasScaling   bool
	MultiConc    bool
}

// RenderHTML renders a completely self-contained offline HTML report to w.
func RenderHTML(w io.Writer, rep *metrics.BenchmarkReport) error {
	if rep == nil {
		return fmt.Errorf("report cannot be nil")
	}
	rawJSON, err := json.Marshal(rep)
	if err != nil {
		return fmt.Errorf("marshal report json: %w", err)
	}
	// Safely escape </script> sequences inside embedded JSON.
	safeJSON := strings.ReplaceAll(string(rawJSON), "</", `<\/`)

	data := htmlTemplateData{
		Report:       rep,
		ReportJSON:   template.JS(safeJSON),
		HasServerTPS: hasAnyServerTimings(rep.Scenarios),
		HasScaling:   hasAnyScaling(rep.Scenarios),
		MultiConc:    len(rep.ConfigSummary.Concurrency) > 1,
	}

	var buf bytes.Buffer
	if err := htmlTmpl.Execute(&buf, data); err != nil {
		return fmt.Errorf("execute html template: %w", err)
	}
	_, err = w.Write(buf.Bytes())
	return err
}

// WriteHTMLFile writes the standalone HTML report to outputPath, creating parent directories if needed.
func WriteHTMLFile(outputPath string, rep *metrics.BenchmarkReport) error {
	dir := filepath.Dir(outputPath)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("create output directory: %w", err)
		}
	}
	var buf bytes.Buffer
	if err := RenderHTML(&buf, rep); err != nil {
		return err
	}
	return os.WriteFile(outputPath, buf.Bytes(), 0o644)
}

func formatMS(ms float64) string {
	if ms <= 0 {
		return "-"
	}
	if ms >= 60_000 {
		mins := int(ms / 60_000)
		secs := (ms - float64(mins)*60_000) / 1000.0
		return fmt.Sprintf("%dm %.1fs", mins, secs)
	}
	if ms >= 1000 {
		return fmt.Sprintf("%.2fs", ms/1000.0)
	}
	if ms >= 10 {
		return fmt.Sprintf("%.1fms", ms)
	}
	return fmt.Sprintf("%.2fms", ms)
}

func formatIntWithCommas(n int) string {
	if n < 0 {
		return "-" + formatIntWithCommas(-n)
	}
	s := fmt.Sprintf("%d", n)
	if len(s) <= 3 {
		return s
	}
	var out strings.Builder
	rem := len(s) % 3
	if rem > 0 {
		out.WriteString(s[:rem])
		if len(s) > rem {
			out.WriteByte(',')
		}
	}
	for i := rem; i < len(s); i += 3 {
		out.WriteString(s[i : i+3])
		if i+3 < len(s) {
			out.WriteByte(',')
		}
	}
	return out.String()
}

func clampPct(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 100 {
		return 100
	}
	return v
}

func statusLabel(s metrics.ScenarioStatus) string {
	switch s {
	case metrics.StatusOK:
		return "OK"
	case metrics.StatusPartial:
		return "Partial"
	case metrics.StatusContextLimit:
		return "Ctx Limit"
	case metrics.StatusSkippedCtxLimit:
		return "Skipped"
	case metrics.StatusCancelled:
		return "Cancelled"
	default:
		return "Error"
	}
}

func statusClass(s metrics.ScenarioStatus) string {
	switch s {
	case metrics.StatusOK:
		return "badge-ok"
	case metrics.StatusPartial:
		return "badge-warn"
	case metrics.StatusContextLimit, metrics.StatusSkippedCtxLimit:
		return "badge-muted"
	default:
		return "badge-err"
	}
}

func categoryClass(cat string) string {
	switch strings.ToLower(cat) {
	case "short":
		return "cat-short"
	case "medium":
		return "cat-medium"
	default:
		return "cat-long"
	}
}

func joinInts(nums []int) string {
	parts := make([]string, len(nums))
	for i, n := range nums {
		parts[i] = fmt.Sprintf("%d", n)
	}
	return strings.Join(parts, ", ")
}

func hasAnyServerTimings(scenarios []metrics.ScenarioSummary) bool {
	for _, s := range scenarios {
		if s.ServerPrefillTPS > 0 || s.ServerDecodeTPS > 0 {
			return true
		}
	}
	return false
}

func hasAnyScaling(scenarios []metrics.ScenarioSummary) bool {
	okCount := 0
	for _, s := range scenarios {
		if s.SuccessfulRequests > 0 {
			okCount++
		}
	}
	return okCount > 0
}
