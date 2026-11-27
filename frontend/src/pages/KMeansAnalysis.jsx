import React, { useState } from "react";
import {
  Network,
  Play,
  Info,
  TableProperties,
  ScatterChart as ScatterIcon,
  Download,
} from "lucide-react";
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  BarChart,
  Bar,
} from "recharts";
import { api } from "../services/api";
import StatCard from "../components/StatCard";

const CLUSTER_COLORS = {
  0: "#2563eb",
  1: "#dc2626",
  2: "#059669",
  3: "#7c3aed",
  4: "#d97706",
  5: "#0891b2",
  6: "#db2777",
  7: "#4b5563",
};

const AVAILABLE_CLUSTERING_FEATURES = [
  "Admission grade",
  "Previous qualification (grade)",
  "Age at enrollment",
  "Curricular units 1st sem (enrolled)",
  "Curricular units 1st sem (approved)",
  "Curricular units 1st sem (grade)",
  "Curricular units 2nd sem (enrolled)",
  "Curricular units 2nd sem (approved)",
  "Curricular units 2nd sem (grade)",
  "Unemployment rate",
  "Inflation rate",
  "GDP",
];

function CustomScatterTooltip({ active, payload }) {
  if (active && payload && payload.length) {
    const pt = payload[0].payload;
    return (
      <div className="bg-navy-950 text-white p-3 rounded-lg shadow-xl border border-navy-800 text-xs font-sans space-y-1">
        <div className="font-bold text-blue-300 border-b border-navy-800 pb-1 flex justify-between gap-4">
          <span>Student #{pt.student_id}</span>
          <span className="text-white font-semibold">{pt.cluster}</span>
        </div>
        <div className="text-slate-300">PCA Coordinates: ({pt.pca1}, {pt.pca2})</div>
        <div className="text-slate-300">Admission Grade: <span className="text-white font-semibold">{pt.admission_grade}</span></div>
        <div className="text-slate-300">1st Sem Approved: <span className="text-white font-semibold">{pt.sem1_approved} units</span></div>
        <div className="text-slate-300">2nd Sem Approved: <span className="text-white font-semibold">{pt.sem2_approved} units</span></div>
        <div className="pt-1 text-[11px] text-amber-300 border-t border-navy-800/80">
          Post-Hoc Target: <strong>{pt.actual_target}</strong>
        </div>
      </div>
    );
  }
  return null;
}

export default function KMeansAnalysis({ clustering, onClusteringUpdate }) {
  const [kValue, setKValue] = useState(clustering?.n_clusters || 3);
  const [selectedFeatures, setSelectedFeatures] = useState(
    clustering?.features_used?.length >= 2 ? clustering.features_used : AVAILABLE_CLUSTERING_FEATURES.slice(0, 9)
  );
  const [compareClusterA, setCompareClusterA] = useState("Cluster 0");
  const [compareClusterB, setCompareClusterB] = useState("Cluster 1");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const toggleFeature = (feat) => {
    setSelectedFeatures((prev) => {
      if (prev.includes(feat)) {
        return prev.length > 2 ? prev.filter((f) => f !== feat) : prev;
      }
      return [...prev, feat];
    });
  };

  const handleRunClustering = async (kToRun) => {
    const k = kToRun || kValue;
    setLoading(true);
    setError(null);
    const res = await api.trainClustering(k, selectedFeatures);
    setLoading(false);
    if (res.success && res.data) {
      if (onClusteringUpdate) onClusteringUpdate(res.data);
    } else {
      setError(res.error || "Clustering execution failed.");
    }
  };

  const data = clustering || {};
  const pcaPoints = data.pca_points || [];
  const clusterDist = data.cluster_distribution || [];
  const summaries = data.cluster_summaries || {};
  const interpretations = data.cluster_interpretations || {};
  const crossTab = data.cross_tabulation || {};
  const kSweep = data.k_sweep_benchmark || [];

  return (
    <div className="space-y-6">
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-slate-100">
          <div>
            <h3 className="font-bold text-navy-950 text-lg flex items-center gap-2">
              <Network className="w-5 h-5 text-navy-700" /> Unsupervised Student Cohort Analysis (K-Means)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Segments student cohorts strictly on standardized academic indicators without using ground-truth outcome labels.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex items-center space-x-1.5 bg-slate-50 p-1.5 rounded-lg border border-slate-200">
              <span className="text-xs font-semibold text-slate-600 pl-2">k:</span>
              {[2, 3, 4, 5, 6].map((k) => (
                <button
                  key={k}
                  onClick={() => {
                    setKValue(k);
                    handleRunClustering(k);
                  }}
                  className={`w-7 h-7 rounded-md text-xs font-bold transition-all ${
                    kValue === k
                      ? "bg-navy-900 text-white shadow-sm"
                      : "bg-white text-slate-700 hover:bg-slate-200 border border-slate-200"
                  }`}
                >
                  {k}
                </button>
              ))}
            </div>

            <button
              onClick={() => handleRunClustering(kValue)}
              disabled={loading}
              className="inline-flex items-center space-x-2 px-4 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg shadow-sm disabled:opacity-50"
            >
              <Play className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              <span>{loading ? "Processing..." : "Run Clustering"}</span>
            </button>

            <a
              href={`${api.getApiBase()}/reports/clustering.csv`}
              className="inline-flex items-center space-x-1.5 px-3 py-2 bg-slate-100 hover:bg-slate-200 text-navy-900 text-xs font-semibold rounded-lg border border-slate-300"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export CSV</span>
            </a>
          </div>
        </div>

        {error && (
          <div className="mt-4 p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900">
            {error}
          </div>
        )}

        <div className="mt-4 pt-4 border-t border-slate-100">
          <div className="text-xs font-semibold text-slate-700 mb-2">
            Clustering Feature Selection ({selectedFeatures.length} selected — minimum 2 required)
          </div>
          <div className="flex flex-wrap gap-2">
            {AVAILABLE_CLUSTERING_FEATURES.map((feat) => {
              const checked = selectedFeatures.includes(feat);
              return (
                <label
                  key={feat}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] cursor-pointer transition-colors ${
                    checked
                      ? "bg-blue-50 border-blue-300 text-navy-900 font-semibold"
                      : "bg-white border-slate-200 text-slate-500"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleFeature(feat)}
                    className="rounded border-slate-300"
                  />
                  <span>{feat}</span>
                </label>
              );
            })}
          </div>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mt-5">
          <StatCard title="Cluster Count" value={`k = ${data.n_clusters || 3}`} subtitle="Configurable (2 to 8)" color="blue" />
          <StatCard title="Silhouette Score" value={data.silhouette_score ?? "N/A"} subtitle="Higher is tighter" color="emerald" />
          <StatCard title="Davies-Bouldin" value={data.davies_bouldin_index ?? "N/A"} subtitle="Lower is better separated" color="purple" />
          <StatCard title="Calinski-Harabasz" value={data.calinski_harabasz_index ?? "N/A"} subtitle="Between/within variance" color="amber" />
          <StatCard
            title="PCA 2D Variance"
            value={`${((data.explained_variance_pca?.[0] || 0) + (data.explained_variance_pca?.[1] || 0)).toFixed(1)}%`}
            subtitle={`Inertia: ${data.inertia ? data.inertia.toLocaleString() : "N/A"}`}
            color="blue"
          />
        </div>
      </div>

      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h4 className="font-bold text-navy-950 text-base flex items-center gap-2">
              <ScatterIcon className="w-5 h-5 text-navy-700" /> Student Cohort Map (2D PCA Projection)
            </h4>
            <p className="text-xs text-slate-500">
              Stratified visualization sample ({pcaPoints.length} of {data.total_records || 4424} records).
            </p>
          </div>
        </div>

        <div className="h-96 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 20, right: 30, bottom: 20, left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis
                type="number"
                dataKey="pca1"
                name="PCA 1"
                tick={{ fontSize: 11, fill: "#64748b" }}
                label={{ value: "Performance Progression Dimension (PCA 1)", position: "insideBottom", offset: -10, fontSize: 12, fill: "#475569" }}
              />
              <YAxis
                type="number"
                dataKey="pca2"
                name="PCA 2"
                tick={{ fontSize: 11, fill: "#64748b" }}
                label={{ value: "Admission & Age Dimension (PCA 2)", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }}
              />
              <ZAxis range={[35, 35]} />
              <Tooltip content={<CustomScatterTooltip />} />
              <Legend verticalAlign="top" align="right" wrapperStyle={{ paddingBottom: "10px", fontSize: "12px" }} />
              {clusterDist.map((c) => {
                const clusterPts = pcaPoints.filter((p) => p.cluster_id === c.cluster_id);
                const color = CLUSTER_COLORS[c.cluster_id % Object.keys(CLUSTER_COLORS).length];
                return (
                  <Scatter
                    key={c.cluster}
                    name={`${c.cluster} (${c.count} students)`}
                    data={clusterPts}
                    fill={color}
                  />
                );
              })}
            </ScatterChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-4 p-3 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-600 flex items-center gap-2">
          <Info className="w-4 h-4 text-navy-700 shrink-0" />
          <span>
            Cohort descriptions summarize observed cluster centroids; unsupervised grouping is descriptive and distinct from individual dropout prediction.
          </span>
        </div>
      </div>

      {kSweep.length > 0 && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-3">
          <h4 className="font-bold text-navy-950 text-base">K-Sweep Stability & Quality Benchmark (k=2..8, K-Means vs GMM)</h4>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={kSweep}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="k" tickFormatter={(v) => `k=${v}`} tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="silhouette_score" name="K-Means Silhouette" fill="#2563eb" radius={[4, 4, 0, 0]} />
                <Bar dataKey="gmm_silhouette_score" name="GMM Silhouette" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="seed_stability_ari" name="Seed Stability (ARI)" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <h4 className="font-bold text-navy-950 text-base mb-1">Observed Academic Characteristics by Cohort</h4>
        <p className="text-xs text-slate-500 mb-4">
          Descriptive names reflect centroid averages across admission and semester completions.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {clusterDist.map((c) => {
            const stats = summaries[c.cluster] || {};
            const interp = interpretations[c.cluster] || {};
            const color = CLUSTER_COLORS[c.cluster_id % Object.keys(CLUSTER_COLORS).length];
            return (
              <div
                key={c.cluster}
                className="p-4 rounded-xl border border-slate-200 bg-white shadow-sm flex flex-col justify-between"
                style={{ borderTop: `4px solid ${color}` }}
              >
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <h5 className="font-bold text-navy-950 text-sm">{interp.cohort_name || c.cluster}</h5>
                    <span className="text-xs px-2 py-0.5 rounded-full font-bold" style={{ backgroundColor: `${color}20`, color }}>
                      {c.count} ({c.percentage}%)
                    </span>
                  </div>
                  <div className="mb-3 p-2.5 bg-slate-50 rounded-lg text-xs leading-relaxed text-slate-700">
                    <span className="font-semibold text-navy-900 block mb-0.5">{c.cluster} — {interp.badge}</span>
                    {interp.academic_profile}
                  </div>
                  <div className="space-y-1.5 text-xs">
                    {[
                      ["Avg Admission Grade", stats["Admission grade"]?.mean],
                      ["Avg Age at Enrollment", `${stats["Age at enrollment"]?.mean ?? "-"} yrs`],
                      ["1st Sem Approved", stats["Curricular units 1st sem (approved)"]?.mean],
                      ["2nd Sem Approved", stats["Curricular units 2nd sem (approved)"]?.mean],
                      ["2nd Sem Avg Grade", stats["Curricular units 2nd sem (grade)"]?.mean],
                    ].map(([label, val]) => (
                      <div key={label} className="flex justify-between py-1 border-b border-slate-100">
                        <span className="text-slate-500">{label}:</span>
                        <span className="font-bold text-navy-950">{val ?? "-"}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h4 className="font-bold text-navy-950 text-base">Side-by-Side Cohort Comparison</h4>
            <p className="text-xs text-slate-500">Compare centroid averages and post-hoc outcome rates between two clusters.</p>
          </div>
          {clusterDist.length >= 2 && (
            <div className="flex items-center gap-2 text-xs">
              <select
                value={clusterDist.some((c) => c.cluster === compareClusterA) ? compareClusterA : clusterDist[0]?.cluster}
                onChange={(e) => setCompareClusterA(e.target.value)}
                className="px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white font-semibold"
              >
                {clusterDist.map((c) => (
                  <option key={c.cluster} value={c.cluster}>
                    {c.cluster} ({interpretations[c.cluster]?.cohort_name || `${c.count} students`})
                  </option>
                ))}
              </select>
              <span className="text-slate-400 font-bold">vs</span>
              <select
                value={clusterDist.some((c) => c.cluster === compareClusterB) ? compareClusterB : clusterDist[1]?.cluster}
                onChange={(e) => setCompareClusterB(e.target.value)}
                className="px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white font-semibold"
              >
                {clusterDist.map((c) => (
                  <option key={c.cluster} value={c.cluster}>
                    {c.cluster} ({interpretations[c.cluster]?.cohort_name || `${c.count} students`})
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
        {clusterDist.length >= 2 && (() => {
          const cA = clusterDist.some((c) => c.cluster === compareClusterA) ? compareClusterA : clusterDist[0]?.cluster;
          const cB = clusterDist.some((c) => c.cluster === compareClusterB) ? compareClusterB : clusterDist[1]?.cluster;
          const sA = summaries[cA] || {};
          const sB = summaries[cB] || {};
          const rowA = crossTab[cA] || {};
          const rowB = crossTab[cB] || {};
          const metrics = [
            "Admission grade",
            "Age at enrollment",
            "Curricular units 1st sem (approved)",
            "Curricular units 2nd sem (approved)",
            "Curricular units 2nd sem (grade)",
          ];
          return (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse border border-slate-200">
                <thead className="bg-slate-100 text-slate-700 font-semibold text-[11px]">
                  <tr>
                    <th className="p-2.5">Metric</th>
                    <th className="p-2.5">{cA}</th>
                    <th className="p-2.5">{cB}</th>
                    <th className="p-2.5">Difference ({cA} − {cB})</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {metrics.map((m) => {
                    const mA = sA[m]?.mean;
                    const mB = sB[m]?.mean;
                    const diff = typeof mA === "number" && typeof mB === "number" ? (mA - mB).toFixed(2) : "-";
                    return (
                      <tr key={m}>
                        <td className="p-2.5 font-semibold text-navy-950">{m}</td>
                        <td className="p-2.5">{mA ?? "-"}</td>
                        <td className="p-2.5">{mB ?? "-"}</td>
                        <td className="p-2.5 font-mono font-bold">{diff !== "-" && Number(diff) > 0 ? `+${diff}` : diff}</td>
                      </tr>
                    );
                  })}
                  <tr className="bg-slate-50/70">
                    <td className="p-2.5 font-semibold text-rose-800">Post-Hoc Dropout Rate %</td>
                    <td className="p-2.5 text-rose-700 font-bold">{rowA.Dropout?.percentage ?? 0}%</td>
                    <td className="p-2.5 text-rose-700 font-bold">{rowB.Dropout?.percentage ?? 0}%</td>
                    <td className="p-2.5 font-mono">
                      {((rowA.Dropout?.percentage ?? 0) - (rowB.Dropout?.percentage ?? 0)).toFixed(1)} pp
                    </td>
                  </tr>
                  <tr className="bg-slate-50/70">
                    <td className="p-2.5 font-semibold text-emerald-800">Post-Hoc Graduate Rate %</td>
                    <td className="p-2.5 text-emerald-700 font-bold">{rowA.Graduate?.percentage ?? 0}%</td>
                    <td className="p-2.5 text-emerald-700 font-bold">{rowB.Graduate?.percentage ?? 0}%</td>
                    <td className="p-2.5 font-mono">
                      {((rowA.Graduate?.percentage ?? 0) - (rowB.Graduate?.percentage ?? 0)).toFixed(1)} pp
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          );
        })()}
      </div>

      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <div className="flex items-center justify-between mb-2">
          <h4 className="font-bold text-navy-950 text-base flex items-center gap-2">
            <TableProperties className="w-5 h-5 text-navy-700" /> Post-Hoc Target Composition Cross-Tabulation
          </h4>
          <span className="text-[11px] font-semibold px-2 py-0.5 rounded bg-blue-50 text-navy-800 border border-blue-200">
            Evaluated Post-Clustering Only
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead className="bg-slate-100 text-slate-700 uppercase font-semibold text-[10px] border-b border-slate-200">
              <tr>
                <th className="p-3">Cluster ID</th>
                <th className="p-3">Actual Dropouts</th>
                <th className="p-3">Actual Enrolled</th>
                <th className="p-3">Actual Graduates</th>
                <th className="p-3">Dominant Pattern</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {Object.entries(crossTab).map(([cName, row]) => {
                const dropPct = row.Dropout?.percentage || 0;
                const gradPct = row.Graduate?.percentage || 0;
                let dominant = "Mixed / Transitional";
                if (dropPct > 60) dominant = `Predominantly Dropout (${dropPct}%)`;
                else if (gradPct > 60) dominant = `Predominantly Graduate (${gradPct}%)`;
                return (
                  <tr key={cName} className="hover:bg-slate-50">
                    <td className="p-3 font-bold text-navy-950">{cName}</td>
                    <td className="p-3 text-rose-700 font-semibold">{row.Dropout?.count || 0} ({dropPct}%)</td>
                    <td className="p-3 text-amber-700 font-semibold">{row.Enrolled?.count || 0} ({row.Enrolled?.percentage || 0}%)</td>
                    <td className="p-3 text-emerald-700 font-semibold">{row.Graduate?.count || 0} ({gradPct}%)</td>
                    <td className="p-3">{dominant}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
