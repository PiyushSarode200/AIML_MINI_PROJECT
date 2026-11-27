import React, { useState, useEffect, useCallback } from "react";
import { BarChart3, Scale, RefreshCw, Sliders, Download, ShieldAlert } from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  LineChart,
  Line,
} from "recharts";
import { api } from "../services/api";
import StatCard from "../components/StatCard";

export default function ModelComparison() {
  const [comparison, setComparison] = useState(null);
  const [experiments, setExperiments] = useState(null);
  const [checkpoint, setCheckpoint] = useState("semester_2");
  const [selectedModelKey, setSelectedModelKey] = useState("hist_gradient_boosting");
  const [activeLabTab, setActiveLabTab] = useState("benchmark");
  const [loading, setLoading] = useState(true);

  const fetchComparison = useCallback(async () => {
    setLoading(true);
    const [compRes, expRes] = await Promise.all([api.getModelsComparison(), api.getExperimentsReport()]);
    if (compRes.success && compRes.data) {
      setComparison(compRes.data);
      const cpModels = compRes.data.checkpoints?.[checkpoint] || compRes.data.models || [];
      const rec = cpModels.find((m) => m.is_recommended) || cpModels[0];
      if (rec) setSelectedModelKey(rec.model_key);
    }
    if (expRes.success && expRes.data) setExperiments(expRes.data);
    setLoading(false);
  }, [checkpoint]);

  useEffect(() => {
    let active = true;
    Promise.all([api.getModelsComparison(), api.getExperimentsReport()]).then(([compRes, expRes]) => {
      if (!active) return;
      if (compRes.success && compRes.data) {
        setComparison(compRes.data);
        const cpModels = compRes.data.checkpoints?.[checkpoint] || compRes.data.models || [];
        const rec = cpModels.find((m) => m.is_recommended) || cpModels[0];
        if (rec) setSelectedModelKey(rec.model_key);
      }
      if (expRes.success && expRes.data) setExperiments(expRes.data);
      setLoading(false);
    });
    return () => {
      active = false;
    };
  }, [checkpoint]);

  const models = comparison?.checkpoints?.[checkpoint] || comparison?.models || [];
  const diagnostics = comparison?.diagnostics?.[checkpoint] || {};
  const selectedModel = models.find((m) => m.model_key === selectedModelKey) || models[0];
  const bestModel = models.find((m) => m.is_recommended) || models[0];

  const chartData = models
    .filter((m) => !m.is_baseline)
    .map((m) => ({
      name: m.model_name.replace(" Classifier", ""),
      Accuracy: m.accuracy,
      "Macro F1": m.macro_f1,
      "Bal Acc": m.balanced_accuracy,
    }));

  const ablations = experiments?.ablations || {};
  const errorAnalysis =
    experiments?.checkpoint_diagnostics?.[checkpoint]?.error_analysis ||
    diagnostics?.error_analysis ||
    {};

  const stageProgression = ["admission", "semester_1", "semester_2"].map((cp) => {
    const cpModels = comparison?.checkpoints?.[cp] || [];
    const rec = cpModels.find((m) => m.is_recommended) || cpModels[0] || {};
    const dropClass = (rec.per_class || []).find((c) => c.class_name === "Dropout") || {};
    return {
      checkpoint: cp,
      model: rec.model_name || "-",
      Accuracy: rec.accuracy ?? 0,
      "Macro F1": rec.macro_f1 ?? 0,
      "Dropout Recall": dropClass.recall ?? 0,
      rocAuc: rec.dropout_metrics?.roc_auc ?? "-",
    };
  });

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="CV-Selected Best Model"
          value={bestModel?.model_name || "Loading..."}
          subtitle={`Test Acc: ${bestModel?.accuracy ?? "-"}% | Macro F1: ${bestModel?.macro_f1 ?? "-"}%`}
          color="emerald"
          badge={checkpoint}
        />
        <StatCard
          title="Resolved-Only Accuracy"
          value={`${diagnostics.resolved_outcomes_only_accuracy ?? "-"}%`}
          subtitle="Excluding censored Enrolled cohort"
          color="blue"
        />
        <StatCard
          title="Calibrated Brier Score"
          value={diagnostics.calibration_comparison?.sigmoid_calibrated_brier ?? "-"}
          subtitle={`Method: ${diagnostics.calibration_comparison?.selected_calibration ?? "sigmoid"}`}
          color="purple"
        />
        <StatCard
          title="Locked Holdout Partition"
          value={`${comparison?.evaluation_summary?.test_samples ?? 885} Students`}
          subtitle="5-Fold CV tuning on 3,539 train rows"
          color="amber"
        />
      </div>

      {/* Controls */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-bold text-slate-600">Checkpoint:</span>
          {["admission", "semester_1", "semester_2"].map((cp) => (
            <button
              key={cp}
              onClick={() => setCheckpoint(cp)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                checkpoint === cp ? "bg-navy-900 text-white border-navy-900" : "bg-slate-50 text-slate-700 border-slate-200"
              }`}
            >
              {cp}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {[
            { id: "benchmark", label: "Model Benchmarks" },
            { id: "ablations", label: "CV Ablations" },
            { id: "calibration", label: "Calibration & Thresholds" },
            { id: "fairness", label: "Fairness & Importance" },
            { id: "errors", label: "Error Analysis & Stages" },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveLabTab(tab.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
                activeLabTab === tab.id ? "bg-blue-50 text-navy-900 border-blue-300" : "bg-white text-slate-600 border-slate-200"
              }`}
            >
              {tab.label}
            </button>
          ))}

          <a
            href={`${api.getApiBase()}/reports/comparison.csv?checkpoint=${checkpoint}`}
            className="inline-flex items-center gap-1 px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-navy-900 text-xs font-semibold rounded-lg border border-slate-300"
          >
            <Download className="w-3.5 h-3.5" /> CSV
          </a>

          <button
            onClick={fetchComparison}
            disabled={loading}
            className="inline-flex items-center gap-1 px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-800 text-xs font-semibold rounded-lg border border-slate-300"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {activeLabTab === "benchmark" && (
        <>
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <h4 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <Scale className="w-5 h-5 text-navy-700" /> Verified Multi-Model Comparison ({checkpoint})
            </h4>
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-50 text-slate-700 font-semibold text-[11px] border-b border-slate-200 uppercase">
                  <tr>
                    <th className="p-3">Model</th>
                    <th className="p-3">CV Macro F1</th>
                    <th className="p-3">Test Acc</th>
                    <th className="p-3">Bal Acc</th>
                    <th className="p-3">Macro F1</th>
                    <th className="p-3">Dropout Recall</th>
                    <th className="p-3">ROC-AUC</th>
                    <th className="p-3">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-medium">
                  {models.map((m) => {
                    const dropRecall = m.dropout_metrics?.recall ?? m.per_class?.[0]?.recall ?? "-";
                    return (
                      <tr
                        key={m.model_key}
                        onClick={() => setSelectedModelKey(m.model_key)}
                        className={`cursor-pointer ${
                          m.model_key === selectedModelKey ? "bg-blue-50/80 font-semibold" : "hover:bg-slate-50/60"
                        }`}
                      >
                        <td className="p-3 text-navy-950 flex items-center gap-2">
                          <span className="font-bold">{m.model_name}</span>
                          {m.is_recommended && (
                            <span className="px-1.5 py-0.5 text-[9px] bg-emerald-100 text-emerald-800 rounded font-semibold border border-emerald-300">
                              Recommended
                            </span>
                          )}
                          {m.is_baseline && (
                            <span className="px-1.5 py-0.5 text-[9px] bg-slate-100 text-slate-600 rounded font-semibold border border-slate-300">
                              Baseline
                            </span>
                          )}
                        </td>
                        <td className="p-3 text-slate-600">
                          {m.cv_5fold_macro_f1 !== null && m.cv_5fold_macro_f1 !== undefined
                            ? `${m.cv_5fold_macro_f1}% ± ${m.cv_5fold_macro_f1_std ?? 0}`
                            : "Holdout Only"}
                        </td>
                        <td className="p-3 font-bold">{m.accuracy}%</td>
                        <td className="p-3">{m.balanced_accuracy}%</td>
                        <td className="p-3 font-bold text-navy-900">{m.macro_f1}%</td>
                        <td className="p-3">{dropRecall}%</td>
                        <td className="p-3">{m.macro_roc_auc ?? "-"}</td>
                        <td className="p-3 text-slate-500">{m.inference_latency?.single_inference_ms ?? "-"} ms</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h4 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <BarChart3 className="w-5 h-5 text-navy-700" /> Performance Comparison Chart
            </h4>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#f1f5f9" />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis domain={[35, 90]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Accuracy" fill="#2563eb" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Macro F1" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Bal Acc" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {selectedModel && (
            <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
              <div className="flex flex-wrap justify-between items-center border-b border-slate-100 pb-3">
                <h4 className="font-bold text-navy-950 text-base flex items-center gap-2">
                  <Sliders className="w-5 h-5 text-navy-700" /> {selectedModel.model_name} — Per-Class & Confusion Matrix
                </h4>
                <div className="text-xs font-mono text-slate-600">
                  Best Params: {JSON.stringify(selectedModel.best_params || {})}
                </div>
              </div>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <table className="w-full text-left text-xs border border-slate-200">
                  <thead className="bg-slate-50 font-semibold text-[11px]">
                    <tr>
                      <th className="p-2.5">Class</th>
                      <th className="p-2.5">Precision</th>
                      <th className="p-2.5">Recall</th>
                      <th className="p-2.5">F1</th>
                      <th className="p-2.5">PR-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {(selectedModel.per_class || []).map((pc) => (
                      <tr key={pc.class_name}>
                        <td className="p-2.5 font-bold">{pc.class_name}</td>
                        <td className="p-2.5">{pc.precision}%</td>
                        <td className="p-2.5">{pc.recall}%</td>
                        <td className="p-2.5 font-bold">{pc.f1_score}%</td>
                        <td className="p-2.5">{pc.pr_auc ?? "-"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                <div className="grid grid-cols-4 gap-2 text-center text-xs border border-slate-200 rounded-lg p-3 bg-slate-50/50">
                  <div className="p-2 text-slate-400 font-semibold text-[10px]">True \ Pred</div>
                  <div className="p-2 font-bold text-rose-700 bg-rose-50 rounded">Dropout</div>
                  <div className="p-2 font-bold text-amber-700 bg-amber-50 rounded">Enrolled</div>
                  <div className="p-2 font-bold text-emerald-700 bg-emerald-50 rounded">Graduate</div>
                  {["Dropout", "Enrolled", "Graduate"].map((rLabel, rIdx) => (
                    <React.Fragment key={rLabel}>
                      <div className="p-2 font-bold text-slate-700 text-left">{rLabel}</div>
                      {[0, 1, 2].map((cIdx) => (
                        <div
                          key={cIdx}
                          className={`p-2 rounded font-bold ${
                            rIdx === cIdx ? "bg-navy-900 text-white" : "bg-white text-slate-600 border border-slate-200"
                          }`}
                        >
                          {selectedModel.confusion_matrix?.[rIdx]?.[cIdx] ?? 0}
                        </div>
                      ))}
                    </React.Fragment>
                  ))}
                </div>
              </div>
            </div>
          )}
        </>
      )}

      {activeLabTab === "ablations" && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h4 className="font-bold text-navy-950 text-sm">Feature Engineering Ablation (5-Fold CV)</h4>
            {Object.entries(ablations.feature_engineering_ablation || {}).map(([mode, res]) => (
              <div key={mode} className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs space-y-1">
                <div className="font-bold text-navy-900">{mode}</div>
                {Object.entries(res).map(([mName, mStats]) => (
                  <div key={mName} className="flex justify-between">
                    <span>{mName}</span>
                    <span className="font-semibold">Macro F1: {mStats.cv_macro_f1_mean}%</span>
                  </div>
                ))}
              </div>
            ))}
          </div>

          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h4 className="font-bold text-navy-950 text-sm">Class Weighting Ablation (5-Fold CV)</h4>
            {Object.entries(ablations.class_imbalance_ablation || {}).map(([mode, res]) => (
              <div key={mode} className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs space-y-1">
                <div className="font-bold text-navy-900">{mode}</div>
                {Object.entries(res).map(([mName, mStats]) => (
                  <div key={mName} className="flex justify-between">
                    <span>{mName}</span>
                    <span className="font-semibold">BalAcc: {mStats.cv_balanced_acc}% | F1: {mStats.cv_macro_f1}%</span>
                  </div>
                ))}
              </div>
            ))}
          </div>

          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h4 className="font-bold text-navy-950 text-sm">Sensitive Feature Ablation (5-Fold CV)</h4>
            {Object.entries(ablations.sensitive_feature_ablation || {}).map(([mode, mStats]) => (
              <div key={mode} className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs space-y-1">
                <div className="font-bold text-navy-900">{mode} ({mStats.feature_count} cols)</div>
                <div>Accuracy: <strong>{mStats.cv_accuracy}%</strong></div>
                <div>Macro F1: <strong>{mStats.cv_macro_f1}%</strong></div>
                <div>Balanced Acc: <strong>{mStats.cv_balanced_acc}%</strong></div>
              </div>
            ))}
          </div>
        </div>
      )}

      {activeLabTab === "calibration" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h4 className="font-bold text-navy-950 text-sm">Dropout Risk Threshold Tradeoffs ({checkpoint})</h4>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-100 font-semibold text-[11px]">
                  <tr>
                    <th className="p-2">Cutoff</th>
                    <th className="p-2">Cohort Flagged</th>
                    <th className="p-2">Dropout Recall</th>
                    <th className="p-2">Dropout Precision</th>
                    <th className="p-2">Missed Dropouts</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(diagnostics.threshold_tradeoffs || []).map((t) => (
                    <tr key={t.threshold}>
                      <td className="p-2 font-bold">{(t.threshold * 100).toFixed(0)}%</td>
                      <td className="p-2">{t.flagged_pct}% ({t.flagged_count})</td>
                      <td className="p-2 font-semibold text-emerald-700">{t.dropout_recall}%</td>
                      <td className="p-2">{t.dropout_precision}%</td>
                      <td className="p-2 text-rose-700">{t.missed_dropouts}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h4 className="font-bold text-navy-950 text-sm">Dropout Reliability / Calibration Curve</h4>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={bestModel?.dropout_metrics?.calibration_curve || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="mean_predicted" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Line type="monotone" dataKey="fraction_positive" name="Observed Dropout Rate" stroke="#2563eb" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeLabTab === "fairness" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h4 className="font-bold text-navy-950 text-sm flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-navy-700" /> Subgroup Fairness Audit ({checkpoint})
            </h4>
            {Object.entries(diagnostics.subgroup_fairness || {}).map(([grp, subMap]) => (
              <div key={grp} className="space-y-1.5">
                <div className="text-xs font-bold text-navy-900">{grp}</div>
                <table className="w-full text-left text-[11px] border border-slate-200">
                  <thead className="bg-slate-50">
                    <tr>
                      <th className="p-2">Subgroup</th>
                      <th className="p-2">N</th>
                      <th className="p-2">Acc</th>
                      <th className="p-2">Dropout Recall</th>
                      <th className="p-2">FPR</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {Object.entries(subMap).map(([subName, stats]) => (
                      <tr key={subName}>
                        <td className="p-2 font-semibold">{subName}</td>
                        <td className="p-2">{stats.count}</td>
                        <td className="p-2">{stats.accuracy}%</td>
                        <td className="p-2 font-bold">{stats.dropout_recall}%</td>
                        <td className="p-2">{stats.dropout_fpr}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </div>

          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
            <h4 className="font-bold text-navy-950 text-sm">Global Permutation Importance (Test Macro-F1 Drop)</h4>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={(diagnostics.permutation_importance || []).slice(0, 10)} layout="vertical" margin={{ left: 30, right: 20 }}>
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="feature" width={150} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="importance_mean" name="Macro-F1 Drop" fill="#2b5b91" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {activeLabTab === "errors" && (
        <div className="space-y-6">
          <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <div>
              <h4 className="font-bold text-navy-950 text-sm">Checkpoint Temporal Progression (Admission → 1st Sem → 2nd Sem)</h4>
              <p className="text-xs text-slate-500">
                Locked holdout test performance (n = 885) demonstrating legitimate information gain without post-cutoff leakage.
              </p>
            </div>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-center">
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stageProgression}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis dataKey="checkpoint" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar dataKey="Accuracy" fill="#2563eb" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Macro F1" fill="#059669" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Dropout Recall" fill="#dc2626" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse border border-slate-200">
                  <thead className="bg-slate-100 font-semibold text-[11px]">
                    <tr>
                      <th className="p-2.5">Checkpoint</th>
                      <th className="p-2.5">CV Winner</th>
                      <th className="p-2.5">Accuracy</th>
                      <th className="p-2.5">Macro F1</th>
                      <th className="p-2.5">Dropout Recall</th>
                      <th className="p-2.5">ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {stageProgression.map((sp) => (
                      <tr key={sp.checkpoint} className={sp.checkpoint === checkpoint ? "bg-blue-50/70 font-semibold" : ""}>
                        <td className="p-2.5 font-mono text-[11px]">{sp.checkpoint}</td>
                        <td className="p-2.5">{sp.model}</td>
                        <td className="p-2.5">{sp.Accuracy}%</td>
                        <td className="p-2.5">{sp["Macro F1"]}%</td>
                        <td className="p-2.5 text-rose-700 font-bold">{sp["Dropout Recall"]}%</td>
                        <td className="p-2.5">{sp.rocAuc}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <div className="flex items-center justify-between">
                <h4 className="font-bold text-navy-950 text-sm">Misclassification Transitions ({checkpoint})</h4>
                <span className="text-[11px] font-semibold px-2 py-0.5 rounded bg-slate-100 text-slate-700">
                  Total Errors: {errorAnalysis.total_errors ?? "-"} ({errorAnalysis.error_rate_pct ?? "-"}%)
                </span>
              </div>
              <table className="w-full text-left text-xs border-collapse border border-slate-200">
                <thead className="bg-slate-100 font-semibold text-[11px]">
                  <tr>
                    <th className="p-2">True Class</th>
                    <th className="p-2">Predicted Class</th>
                    <th className="p-2">Test Count</th>
                    <th className="p-2">Share of Errors</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(errorAnalysis.confusion_transitions || []).map((tr, idx) => {
                    const parts = typeof tr.transition === "string" ? tr.transition.split(" -> ") : [];
                    const trueCls = tr.true_class || parts[0] || "-";
                    const predCls = tr.predicted_class || parts[1] || "-";
                    return (
                      <tr key={`${tr.transition || trueCls}-${idx}`}>
                        <td className="p-2 font-bold text-navy-950">{trueCls}</td>
                        <td className="p-2 font-semibold text-amber-800">{predCls}</td>
                        <td className="p-2 font-mono">{tr.count}</td>
                        <td className="p-2 font-mono text-slate-600">{tr.share_of_errors_pct ?? "-"}%</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
              <h4 className="font-bold text-navy-950 text-sm">Dropout False Negative Profile & Enrolled Ambiguity</h4>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg">
                  <div className="text-[10px] font-bold uppercase text-rose-700">Missed Dropouts (Test)</div>
                  <div className="text-xl font-black text-rose-950">
                    {errorAnalysis.dropout_false_negatives_count ?? "-"}
                  </div>
                </div>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg">
                  <div className="text-[10px] font-bold uppercase text-slate-500">Test Error Rate</div>
                  <div className="text-xl font-black text-navy-950">
                    {errorAnalysis.error_rate_pct !== undefined ? `${errorAnalysis.error_rate_pct}%` : "-"}
                  </div>
                </div>
              </div>
              {errorAnalysis.dropout_false_negative_profile && (
                <table className="w-full text-left text-[11px] border-collapse border border-slate-200">
                  <thead className="bg-slate-100 font-semibold">
                    <tr>
                      <th className="p-2">Indicator</th>
                      <th className="p-2">Missed Dropouts Mean</th>
                      <th className="p-2">Detected Dropouts Mean</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {Object.entries(errorAnalysis.dropout_false_negative_profile).map(([feat, stats]) => (
                      <tr key={feat}>
                        <td className="p-2 font-semibold text-navy-950">{feat}</td>
                        <td className="p-2 font-mono">{stats?.missed_dropout_mean ?? "-"}</td>
                        <td className="p-2 font-mono text-slate-600">{stats?.detected_dropout_mean ?? "-"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              <p className="text-[11px] text-slate-600 leading-relaxed">
                Most holdout errors involve the right-censored <strong>Enrolled</strong> cohort overlapping with moderate-grade Graduates and late-term Dropouts. Binary Dropout screening calibrates probabilities independently to avoid under-flagging.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
