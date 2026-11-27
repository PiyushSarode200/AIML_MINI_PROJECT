import React, { useState, useEffect } from "react";
import { Upload, FileSpreadsheet, Download, AlertTriangle, CheckCircle2, Sliders } from "lucide-react";
import { api } from "../services/api";
import StatCard from "../components/StatCard";

export default function BatchPrediction() {
  const [checkpoint, setCheckpoint] = useState("semester_2");
  const [model, setModel] = useState("auto");
  const [gradeScale, setGradeScale] = useState("20_point_native");
  const [mappingJsonText, setMappingJsonText] = useState("");
  const [showMapper, setShowMapper] = useState(false);
  const [templateInfo, setTemplateInfo] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  useEffect(() => {
    let active = true;
    api.getMappingTemplate().then((res) => {
      if (active && res.success && res.data) {
        setTemplateInfo(res.data);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setResult(null);

    const trimmedMap = mappingJsonText.trim();
    if (trimmedMap) {
      try {
        const parsed = JSON.parse(trimmedMap);
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
          setError('Custom column mapping must be a JSON object, e.g. {"adm_score": "Admission grade"}.');
          return;
        }
      } catch {
        setError("Custom column mapping contains invalid JSON syntax.");
        return;
      }
    }

    setLoading(true);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("checkpoint", checkpoint);
    fd.append("model", model);
    fd.append("grade_scale", gradeScale);
    if (trimmedMap) {
      fd.append("mapping_json", trimmedMap);
    }

    const res = await api.predictBatch(fd);
    setLoading(false);
    if (res.success) {
      setResult(res);
    } else {
      setError(res.error || "Batch prediction failed.");
    }
  };

  const loadSampleMapping = () => {
    setMappingJsonText(
      JSON.stringify(
        {
          adm_score: "Admission grade",
          age_years: "Age at enrollment",
          fee_paid: "Tuition fees up to date",
          sem2_gpa: "Curricular units 2nd sem (grade)",
          sem2_passed: "Curricular units 2nd sem (approved)",
          sem2_enrolled: "Curricular units 2nd sem (enrolled)",
        },
        null,
        2
      )
    );
  };

  const downloadCsv = () => {
    if (!result?.predictions?.length) return;
    const headers = ["Row", "Identifier", "Predicted Class", "Dropout Risk %", "Risk Tier", "Missing Attributes"];
    const lines = [headers.join(",")];
    for (const p of result.predictions) {
      lines.push([
        p.row_index + 1,
        `"${String(p.identifier).replace(/"/g, '""')}"`,
        p.predicted_class,
        p.dropout_probability,
        p.risk_level,
        p.missing_features_count,
      ].join(","));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `batch_predictions_${checkpoint}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <h3 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <FileSpreadsheet className="w-5 h-5 text-navy-700" /> Bulk Student Cohort Scoring
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Upload a CSV or Excel cohort file to run validated, checkpoint-isolated risk predictions with per-row diagnostics.
            </p>
          </div>
          <label className="cursor-pointer inline-flex items-center space-x-2 px-4 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg shadow-sm transition-colors">
            <Upload className="w-4 h-4" />
            <span>{loading ? "Scoring Cohort..." : "Upload CSV / XLSX"}</span>
            <input type="file" accept=".csv,.xlsx,.xls" onChange={handleUpload} disabled={loading} className="hidden" />
          </label>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Prediction Checkpoint</label>
            <select
              value={checkpoint}
              onChange={(e) => setCheckpoint(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
            >
              <option value="admission">Stage A: Admission / Enrollment (24 features)</option>
              <option value="semester_1">Stage B: End of 1st Semester (30 features)</option>
              <option value="semester_2">Stage C: End of 2nd Semester (36 features)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Model Pipeline</label>
            <select
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
            >
              <option value="auto">Active Approved Model (Registry Recommended)</option>
              <option value="hist_gradient_boosting">HistGradientBoosting Classifier</option>
              <option value="stacking_ensemble">Stacking Ensemble (OOF)</option>
              <option value="random_forest">Random Forest Classifier</option>
              <option value="logistic_regression">Logistic Regression (Scaled + One-Hot)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Institutional Grade Scale</label>
            <select
              value={gradeScale}
              onChange={(e) => setGradeScale(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
            >
              <option value="20_point_native">0–20 Scale (UCI Native)</option>
              <option value="10_point_cgpa">0–10 CGPA / GPA (Auto-scaled × 2)</option>
              <option value="100_point_percentage">0–100% Marks (Auto-scaled ÷ 5)</option>
            </select>
          </div>
        </div>

        <div className="pt-1">
          <button
            type="button"
            onClick={() => setShowMapper((prev) => !prev)}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-navy-800 hover:text-navy-950"
          >
            <Sliders className="w-3.5 h-3.5" />
            <span>{showMapper ? "Hide Institutional Column Mapper" : "Configure Institutional Column Mapping (SIS / LMS Headers)"}</span>
          </button>

          {showMapper && (
            <div className="mt-3 p-4 bg-slate-50 border border-slate-200 rounded-xl space-y-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-bold text-navy-950">Optional Custom Column Mapping JSON</div>
                  <div className="text-[11px] text-slate-600">
                    Map external SIS/CSV header names to canonical UCI features. Built-in aliases (case/whitespace differences) also apply automatically.
                  </div>
                </div>
                <button
                  type="button"
                  onClick={loadSampleMapping}
                  className="px-2.5 py-1 bg-white border border-slate-300 hover:bg-slate-100 rounded text-[11px] font-semibold text-navy-900"
                >
                  Insert Sample Mapping
                </button>
              </div>
              <textarea
                rows={4}
                value={mappingJsonText}
                onChange={(e) => setMappingJsonText(e.target.value)}
                placeholder='{"adm_score": "Admission grade", "sem2_gpa": "Curricular units 2nd sem (grade)"}'
                className="w-full p-2.5 font-mono text-[11px] border border-slate-300 rounded-lg bg-white"
              />
              {templateInfo?.canonical_features?.length > 0 && (
                <div className="text-[11px] text-slate-600">
                  <strong>Canonical Target Columns ({templateInfo.canonical_features.length}):</strong>{" "}
                  <span className="font-mono text-[10px]">
                    {templateInfo.canonical_features.slice(0, 12).join(", ")} ...
                  </span>
                </div>
              )}
            </div>
          )}
        </div>

        {error && (
          <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {result && (
        <div className="space-y-5">
          {result.mapping_audit && (
            <div className="bg-blue-50 border border-blue-200 rounded-xl p-3.5 text-xs text-navy-900 flex flex-wrap items-center justify-between gap-2">
              <span>
                <strong>Institutional Adapter Audit:</strong> Scale{" "}
                <code className="bg-white px-1.5 py-0.5 rounded border border-blue-200">
                  {result.mapping_audit.grade_scale_applied || "20_point_native"}
                </code>{" "}
                (×{result.mapping_audit.scale_factor ?? 1}) |{" "}
                {Object.keys(result.mapping_audit.renamed_columns || {}).length} column alias(es) applied |{" "}
                {result.mapping_audit.canonical_columns_present ?? 0}/36 canonical features matched
              </span>
            </div>
          )}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <StatCard title="Processed Rows" value={result.valid_rows} subtitle={`Out of ${result.total_rows} uploaded`} color="blue" />
            <StatCard title="High Risk Flagged" value={result.risk_summary?.High || 0} subtitle="Priority advisor review" color="rose" />
            <StatCard title="Moderate Risk" value={result.risk_summary?.Moderate || 0} subtitle="Monitor trajectory" color="amber" />
            <StatCard title="Invalid Rows" value={result.invalid_rows} subtitle="Rejected by schema rules" color={result.invalid_rows > 0 ? "rose" : "emerald"} />
          </div>

          {result.row_errors?.length > 0 && (
            <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 text-xs space-y-1.5">
              <div className="font-bold text-amber-900">Per-Row Validation Rejections (First {result.row_errors.length})</div>
              {result.row_errors.slice(0, 8).map((re) => (
                <div key={re.row_index} className="text-amber-800">
                  Row #{re.row_index + 1}: {re.errors.join("; ")}
                </div>
              ))}
            </div>
          )}

          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-bold text-navy-950">
                <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                <span>Batch Risk Assessment Output ({result.predictions.length} records)</span>
              </div>
              <button
                onClick={downloadCsv}
                className="inline-flex items-center space-x-1.5 px-3 py-1.5 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Export CSV</span>
              </button>
            </div>

            <div className="overflow-x-auto max-h-96">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-100 text-slate-700 font-semibold text-[11px] sticky top-0 border-b border-slate-200">
                  <tr>
                    <th className="p-2.5">Row</th>
                    <th className="p-2.5">Identifier</th>
                    <th className="p-2.5">Predicted Outcome</th>
                    <th className="p-2.5">Dropout Probability</th>
                    <th className="p-2.5">Risk Tier</th>
                    <th className="p-2.5">Missing Features</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {result.predictions.slice(0, 100).map((p) => (
                    <tr key={p.row_index} className="hover:bg-slate-50">
                      <td className="p-2.5 text-slate-500">{p.row_index + 1}</td>
                      <td className="p-2.5 font-semibold text-navy-950">{p.identifier}</td>
                      <td className="p-2.5 font-medium">{p.predicted_class}</td>
                      <td className="p-2.5 font-bold">
                        {p.abstained || p.dropout_probability === null ? "Abstained" : `${p.dropout_probability}%`}
                      </td>
                      <td className="p-2.5">
                        <span
                          className={`px-2 py-0.5 rounded text-[11px] font-bold ${
                            p.risk_level === "High"
                              ? "bg-rose-100 text-rose-800"
                              : p.risk_level === "Moderate"
                              ? "bg-amber-100 text-amber-800"
                              : p.risk_level === "Abstained"
                              ? "bg-orange-100 text-orange-900"
                              : "bg-emerald-100 text-emerald-800"
                          }`}
                        >
                          {p.risk_level}
                        </span>
                      </td>
                      <td className="p-2.5 text-slate-500">{p.missing_features_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
