import React, { useState, useEffect } from "react";
import {
  BrainCircuit,
  Play,
  Sliders,
  BookOpen,
  CalendarCheck,
  ClipboardList,
  AlertCircle,
  AlertTriangle,
  Scale,
  BarChart3,
} from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, ReferenceLine } from "recharts";
import { api } from "../services/api";
import DisclaimerBanner from "../components/DisclaimerBanner";

const CHECKPOINT_INFO = {
  admission: {
    label: "Stage A: Admission / Enrollment",
    desc: "Uses strictly admission, demographic, financial, and macro attributes (24 features). Zero future semester leakage.",
  },
  semester_1: {
    label: "Stage B: End of 1st Semester",
    desc: "Includes admission attributes + 1st semester curricular completion and grades (30 features).",
  },
  semester_2: {
    label: "Stage C: End of 2nd Semester",
    desc: "Full 36-feature profile including 1st and 2nd semester performance progression.",
  },
};

function getTargetBadgeStyle(cls) {
  switch (cls) {
    case "Graduate":
      return "bg-emerald-100 text-emerald-800 border-emerald-300";
    case "Dropout":
      return "bg-rose-100 text-rose-800 border-rose-300";
    case "Abstained":
      return "bg-orange-100 text-orange-900 border-orange-300";
    default:
      return "bg-amber-100 text-amber-800 border-amber-300";
  }
}

function getRiskBadge(risk) {
  if (risk === "Abstained") return "bg-orange-100 text-orange-900 border-orange-300";
  if (risk === "High") return "bg-rose-100 text-rose-800 border-rose-300";
  if (risk === "Moderate") return "bg-amber-100 text-amber-800 border-amber-300";
  return "bg-emerald-100 text-emerald-800 border-emerald-300";
}

export default function KStarPrediction() {
  const [checkpoint, setCheckpoint] = useState("semester_2");
  const [formData, setFormData] = useState({
    "Admission grade": 130.0,
    "Previous qualification (grade)": 132.0,
    "Age at enrollment": 20,
    "Application order": 1,
    "Course": 9119,
    "Daytime/evening attendance": 1,
    "Tuition fees up to date": 1,
    "Scholarship holder": 1,
    "Debtor": 0,
    "Gender": 0,
    "Marital status": 1,
    "Displaced": 0,
    "Curricular units 1st sem (enrolled)": 6,
    "Curricular units 1st sem (evaluations)": 6,
    "Curricular units 1st sem (approved)": 6,
    "Curricular units 1st sem (grade)": 13.5,
    "Curricular units 1st sem (without evaluations)": 0,
    "Curricular units 2nd sem (enrolled)": 6,
    "Curricular units 2nd sem (evaluations)": 6,
    "Curricular units 2nd sem (approved)": 6,
    "Curricular units 2nd sem (grade)": 14.0,
    "Curricular units 2nd sem (without evaluations)": 0,
  });

  const [selectedModel, setSelectedModel] = useState("auto");
  const [samples, setSamples] = useState([]);
  const [predicting, setPredicting] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [predictionResult, setPredictionResult] = useState(null);
  const [modelComparisons, setModelComparisons] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);

  useEffect(() => {
    let active = true;
    api.getSampleStudents(6).then((res) => {
      if (active && res.success && res.samples) setSamples(res.samples);
    });
    return () => {
      active = false;
    };
  }, []);

  const handleInputChange = (field, value) => {
    setFormData((prev) => ({
      ...prev,
      [field]: value === "" ? "" : Number(value),
    }));
  };

  const handleLoadSample = (sample) => {
    const updated = { ...formData };
    for (const key of Object.keys(formData)) {
      if (sample[key] !== undefined) updated[key] = sample[key];
    }
    setFormData(updated);
    setPredictionResult(null);
    setModelComparisons(null);
    setErrorMsg(null);
  };

  const buildCheckpointPayload = () => {
    const payload = { ...formData };
    if (checkpoint === "admission") {
      for (const k of Object.keys(payload)) {
        if (k.includes("1st sem") || k.includes("2nd sem")) delete payload[k];
      }
    } else if (checkpoint === "semester_1") {
      for (const k of Object.keys(payload)) {
        if (k.includes("2nd sem")) delete payload[k];
      }
    }
    return payload;
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setPredicting(true);
    setErrorMsg(null);
    setPredictionResult(null);

    const payload = buildCheckpointPayload();
    const res = await api.predictModel(payload, selectedModel, checkpoint);
    setPredicting(false);
    if (res.success) {
      setPredictionResult(res);
    } else {
      setErrorMsg(res.validation_errors?.join(" ") || res.error || "Prediction failed.");
    }
  };

  const handleCompareModels = async () => {
    setComparing(true);
    setErrorMsg(null);
    const payload = buildCheckpointPayload();
    const res = await api.compareStudentModels(payload, checkpoint);
    setComparing(false);
    if (res.success) {
      setModelComparisons(res.comparisons || []);
    } else {
      setErrorMsg(res.error || "Failed to compare models.");
    }
  };

  const xaiData = (predictionResult?.explanation?.top_contributors || []).map((c) => ({
    name: c.feature.replace("Curricular units ", "").replace(" (approved)", " App").replace(" (grade)", " Grd"),
    fullFeature: c.feature,
    impact: c.dropout_impact_pct,
  }));

  return (
    <div className="space-y-6">
      <DisclaimerBanner compact={true} />

      {/* Temporal Checkpoint Selector */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h4 className="font-bold text-navy-950 text-sm">Select Academic Prediction Checkpoint</h4>
            <p className="text-xs text-slate-500">{CHECKPOINT_INFO[checkpoint].desc}</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(CHECKPOINT_INFO).map(([cpKey, info]) => (
              <button
                key={cpKey}
                type="button"
                onClick={() => {
                  setCheckpoint(cpKey);
                  setPredictionResult(null);
                  setModelComparisons(null);
                }}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
                  checkpoint === cpKey
                    ? "bg-navy-900 text-white border-navy-900"
                    : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                }`}
              >
                {info.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm col-span-1 lg:col-span-2">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 mb-4 border-b border-slate-100 gap-3">
            <div>
              <h4 className="font-bold text-navy-950 text-base flex items-center gap-2">
                <BrainCircuit className="w-5 h-5 text-navy-700" /> Student Profile Input ({CHECKPOINT_INFO[checkpoint].label})
              </h4>
            </div>

            <div className="flex items-center space-x-1.5">
              <span className="text-xs font-semibold text-slate-500 hidden sm:inline">Sample:</span>
              {samples.map((s, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => handleLoadSample(s)}
                  className="px-2 py-1 text-[11px] font-semibold rounded bg-slate-100 hover:bg-navy-100 text-navy-800 border border-slate-200"
                  title={`Ground Truth: ${s.Target}`}
                >
                  #{idx + 1} ({s.Target?.[0]})
                </button>
              ))}
            </div>
          </div>

          <form onSubmit={handlePredict} className="space-y-4">
            <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <label className="text-xs font-bold text-navy-950 flex items-center gap-1.5">
                <Sliders className="w-4 h-4 text-navy-700" /> Prediction Model:
              </label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="px-3 py-1.5 text-xs font-semibold text-navy-900 bg-white border border-slate-300 rounded-md"
              >
                <option value="auto">Recommended Registry Model (Auto)</option>
                <option value="soft_voting_ensemble">Soft Voting Ensemble</option>
                <option value="stacking_ensemble">Stacking Ensemble (OOF)</option>
                <option value="extra_trees">Extra Trees Classifier</option>
                <option value="random_forest">Random Forest Classifier</option>
                <option value="hist_gradient_boosting">HistGradientBoosting Classifier</option>
                <option value="gradient_boosting">Gradient Boosting Classifier</option>
                <option value="logistic_regression">Logistic Regression (Scaled + One-Hot)</option>
                <option value="decision_tree">Decision Tree Classifier</option>
                <option value="kstar">Weka K-Star (K*) via WekaBridge</option>
              </select>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Admission Grade (0–200)</label>
                <input
                  type="number"
                  step="0.1"
                  value={formData["Admission grade"]}
                  onChange={(e) => handleInputChange("Admission grade", e.target.value)}
                  className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Prev Qual Grade (0–200)</label>
                <input
                  type="number"
                  step="0.1"
                  value={formData["Previous qualification (grade)"]}
                  onChange={(e) => handleInputChange("Previous qualification (grade)", e.target.value)}
                  className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Age at Enrollment</label>
                <input
                  type="number"
                  value={formData["Age at enrollment"]}
                  onChange={(e) => handleInputChange("Age at enrollment", e.target.value)}
                  className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Tuition Up to Date</label>
                <select
                  value={formData["Tuition fees up to date"]}
                  onChange={(e) => handleInputChange("Tuition fees up to date", e.target.value)}
                  className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg bg-white"
                >
                  <option value={1}>1 (Up to date)</option>
                  <option value={0}>0 (Overdue)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Institutional Debtor</label>
                <select
                  value={formData["Debtor"]}
                  onChange={(e) => handleInputChange("Debtor", e.target.value)}
                  className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg bg-white"
                >
                  <option value={0}>0 (No)</option>
                  <option value={1}>1 (Debtor)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Scholarship Holder</label>
                <select
                  value={formData["Scholarship holder"]}
                  onChange={(e) => handleInputChange("Scholarship holder", e.target.value)}
                  className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg bg-white"
                >
                  <option value={0}>0 (No)</option>
                  <option value={1}>1 (Yes)</option>
                </select>
              </div>

              {(checkpoint === "semester_1" || checkpoint === "semester_2") && (
                <>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">1st Sem Enrolled</label>
                    <input
                      type="number"
                      value={formData["Curricular units 1st sem (enrolled)"]}
                      onChange={(e) => handleInputChange("Curricular units 1st sem (enrolled)", e.target.value)}
                      className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">1st Sem Approved</label>
                    <input
                      type="number"
                      value={formData["Curricular units 1st sem (approved)"]}
                      onChange={(e) => handleInputChange("Curricular units 1st sem (approved)", e.target.value)}
                      className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">1st Sem Grade (0–20)</label>
                    <input
                      type="number"
                      step="0.1"
                      value={formData["Curricular units 1st sem (grade)"]}
                      onChange={(e) => handleInputChange("Curricular units 1st sem (grade)", e.target.value)}
                      className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                    />
                  </div>
                </>
              )}

              {checkpoint === "semester_2" && (
                <>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">2nd Sem Enrolled</label>
                    <input
                      type="number"
                      value={formData["Curricular units 2nd sem (enrolled)"]}
                      onChange={(e) => handleInputChange("Curricular units 2nd sem (enrolled)", e.target.value)}
                      className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">2nd Sem Approved</label>
                    <input
                      type="number"
                      value={formData["Curricular units 2nd sem (approved)"]}
                      onChange={(e) => handleInputChange("Curricular units 2nd sem (approved)", e.target.value)}
                      className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1">2nd Sem Grade (0–20)</label>
                    <input
                      type="number"
                      step="0.1"
                      value={formData["Curricular units 2nd sem (grade)"]}
                      onChange={(e) => handleInputChange("Curricular units 2nd sem (grade)", e.target.value)}
                      className="w-full px-3 py-1.5 text-xs border border-slate-300 rounded-lg"
                    />
                  </div>
                </>
              )}
            </div>

            {errorMsg && (
              <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800">
                {errorMsg}
              </div>
            )}

            <div className="pt-4 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                onClick={handleCompareModels}
                disabled={comparing}
                className="px-4 py-2 bg-slate-100 hover:bg-slate-200 text-navy-900 text-xs font-semibold rounded-lg border border-slate-300 inline-flex items-center gap-1.5"
              >
                <Scale className="w-3.5 h-3.5" />
                <span>{comparing ? "Comparing..." : "Compare All Models for Student"}</span>
              </button>

              <button
                type="submit"
                disabled={predicting}
                className="px-5 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg shadow-sm flex items-center gap-2 disabled:opacity-50"
              >
                <Play className="w-3.5 h-3.5" />
                <span>{predicting ? "Evaluating..." : "Predict Risk & Explain"}</span>
              </button>
            </div>
          </form>
        </div>

        {/* Outcome Panel */}
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
          <div>
            <h4 className="font-bold text-navy-950 text-base mb-1">Calibrated Risk Output</h4>
            <p className="text-xs text-slate-500 mb-4">Multiclass prediction & calibrated dropout risk</p>

            {predictionResult ? (
              <div className="space-y-4">
                <div className={`p-4 rounded-xl border text-center space-y-1.5 ${getTargetBadgeStyle(predictionResult.predicted_class)}`}>
                  <span className="text-[10px] uppercase font-bold tracking-wider opacity-80">
                    Predicted Outcome ({predictionResult.checkpoint})
                  </span>
                  <div className="text-2xl font-black">{predictionResult.predicted_class}</div>
                  <div className="text-[11px] font-medium">
                    {predictionResult.model_used} ({predictionResult.latency_ms} ms)
                  </div>
                </div>

                {predictionResult.abstained && (
                  <div className="p-3 bg-orange-50 border border-orange-300 rounded-xl text-xs text-orange-950 space-y-1">
                    <div className="font-bold flex items-center gap-1.5">
                      <AlertTriangle className="w-4 h-4 text-orange-700 shrink-0" />
                      <span>Safe Prediction Abstention Triggered</span>
                    </div>
                    <p className="text-[11px] leading-relaxed">
                      {predictionResult.abstention_reason ||
                        "Too many required checkpoint features are missing to produce a trustworthy risk estimate."}
                    </p>
                    <p className="text-[10px] text-orange-800">
                      Missing inputs: {predictionResult.missing_features_count} features. Switch to Stage A (admission) or supply semester enrollment/grade fields before scoring.
                    </p>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2 text-center text-xs">
                  <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-lg">
                    <div className="text-[10px] font-bold text-slate-500 uppercase mb-1">Dropout Probability</div>
                    <div className="text-lg font-black text-navy-950">
                      {predictionResult.abstained || predictionResult.dropout_probability === null
                        ? "Abstained"
                        : `${predictionResult.dropout_probability}%`}
                    </div>
                  </div>
                  <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-lg">
                    <div className="text-[10px] font-bold text-slate-500 uppercase mb-1">Risk Tier</div>
                    <span className={`px-2 py-0.5 rounded text-[11px] font-bold border ${getRiskBadge(predictionResult.risk_level)}`}>
                      {predictionResult.risk_level}
                    </span>
                  </div>
                </div>

                <div className="text-[11px] text-slate-600 bg-slate-50 p-2.5 rounded-lg border border-slate-200">
                  <strong>Uncertainty:</strong> {predictionResult.uncertainty_level}
                  <br />
                  <span className="text-[10px] text-slate-500">{predictionResult.calibration_note}</span>
                </div>

                {predictionResult.probabilities && !predictionResult.abstained && (
                  <div className="space-y-2 p-3 bg-slate-50 rounded-xl border border-slate-200 text-xs">
                    <span className="font-bold text-navy-950 block mb-1">Class Probabilities</span>
                    {Object.entries(predictionResult.probabilities).map(([cName, prob]) => (
                      <div key={cName} className="space-y-1">
                        <div className="flex justify-between text-[11px] font-medium text-slate-700">
                          <span>{cName}</span>
                          <span className="font-bold">{prob}%</span>
                        </div>
                        <div className="w-full bg-slate-200 h-2 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              cName === "Graduate" ? "bg-emerald-500" : cName === "Dropout" ? "bg-rose-500" : "bg-amber-500"
                            }`}
                            style={{ width: `${Math.min(prob, 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="p-8 rounded-xl border-2 border-dashed border-slate-200 text-center space-y-2 text-slate-400">
                <BrainCircuit className="w-8 h-8 mx-auto text-slate-300" />
                <div className="text-xs font-semibold text-slate-600">Ready for Assessment</div>
                <p className="text-[11px]">Choose an academic checkpoint and submit student indicators.</p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Local Explainable AI Panel */}
      {xaiData.length > 0 && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
          <div>
            <h4 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <BarChart3 className="w-5 h-5 text-navy-700" /> Local Explainable AI Attribution (Dropout Risk Shift %)
            </h4>
            <p className="text-xs text-slate-500">
              {predictionResult.explanation.method}. Positive values increase predicted dropout probability; negative values reduce it.
            </p>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={xaiData} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
                <XAxis type="number" tickFormatter={(v) => `${v > 0 ? "+" : ""}${v}%`} tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={130} tick={{ fontSize: 11 }} />
                <Tooltip formatter={(val, _n, item) => [`${val > 0 ? "+" : ""}${val}%`, item.payload.fullFeature]} />
                <ReferenceLine x={0} stroke="#64748b" />
                <Bar dataKey="impact" radius={[0, 4, 4, 0]}>
                  {xaiData.map((entry, idx) => (
                    <Cell key={`xai-${idx}`} fill={entry.impact > 0 ? "#ef4444" : "#10b981"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="text-[11px] text-slate-500 bg-slate-50 p-2.5 rounded border border-slate-200">
            {predictionResult.explanation.causation_disclaimer}
          </div>
        </div>
      )}

      {/* Multi-Model Comparison for Single Student */}
      {modelComparisons && modelComparisons.length > 0 && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-3">
          <h4 className="font-bold text-navy-950 text-sm">Cross-Model Comparison for This Student ({checkpoint})</h4>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="bg-slate-100 text-slate-700 font-semibold text-[11px]">
                <tr>
                  <th className="p-2.5">Model</th>
                  <th className="p-2.5">Predicted Class</th>
                  <th className="p-2.5">Dropout Risk %</th>
                  <th className="p-2.5">Risk Tier</th>
                  <th className="p-2.5">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {modelComparisons.map((m) => (
                  <tr key={m.model_key}>
                    <td className="p-2.5 font-bold text-navy-950">{m.model_used}</td>
                    <td className="p-2.5">{m.predicted_class}</td>
                    <td className="p-2.5 font-bold">{m.dropout_probability}%</td>
                    <td className="p-2.5">{m.risk_level}</td>
                    <td className="p-2.5 text-slate-500">{m.latency_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Supportive Advisor Recommendations */}
      {predictionResult?.recommendations && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
          <h4 className="font-bold text-navy-950 text-base flex items-center gap-2">
            <ClipboardList className="w-5 h-5 text-navy-700" /> Advisor Support Recommendations
          </h4>
          <div className="p-3.5 bg-amber-50/70 border border-amber-200 rounded-lg text-xs space-y-1">
            <div className="font-bold text-amber-900 flex items-center gap-1.5">
              <AlertCircle className="w-4 h-4 shrink-0" /> Flagged Indicators:
            </div>
            <ul className="list-disc list-inside text-amber-800 space-y-0.5">
              {predictionResult.recommendations.risk_factors.map((rf, idx) => (
                <li key={idx}>{rf}</li>
              ))}
            </ul>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            {[
              { title: "Study Guidance", icon: BookOpen, items: predictionResult.recommendations.study_recommendations },
              { title: "Attendance & Exams", icon: CalendarCheck, items: predictionResult.recommendations.attendance_recommendations },
              { title: "Advising & Financial Support", icon: ClipboardList, items: predictionResult.recommendations.assignment_recommendations },
            ].map((sec) => {
              const Icon = sec.icon;
              return (
                <div key={sec.title} className="p-4 bg-slate-50 border border-slate-200 rounded-lg space-y-2">
                  <div className="font-bold text-navy-950 flex items-center gap-1.5 border-b border-slate-200 pb-2">
                    <Icon className="w-4 h-4 text-navy-700" /> {sec.title}
                  </div>
                  <ul className="space-y-1.5 text-slate-600">
                    {sec.items.map((rec, idx) => (
                      <li key={idx}>• {rec}</li>
                    ))}
                  </ul>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
