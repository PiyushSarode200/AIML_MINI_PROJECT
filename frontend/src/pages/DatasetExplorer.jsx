import React, { useState, useEffect } from "react";
import {
  Upload,
  CheckCircle,
  AlertTriangle,
  Database,
  Eye,
  ListFilter,
  Search,
  BookOpen,
  RotateCcw,
} from "lucide-react";
import { api } from "../services/api";

export default function DatasetExplorer({ summary, onDatasetReload }) {
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState(null);
  const [uploadError, setUploadError] = useState(null);
  const [searchTerm, setSearchTerm] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("all");
  const [activeTabSub, setActiveTabSub] = useState("preview");
  const [correlations, setCorrelations] = useState([]);
  const [dictionary, setDictionary] = useState([]);

  useEffect(() => {
    let active = true;
    Promise.all([api.getFeatureCorrelations(), api.getDataDictionary()]).then(([cRes, dRes]) => {
      if (!active) return;
      if (cRes.success && cRes.data) setCorrelations(cRes.data);
      if (dRes.success && dRes.data?.features) setDictionary(dRes.data.features);
    });
    return () => {
      active = false;
    };
  }, [summary?.dataset_label]);

  const totalRecords = summary?.total_records || 0;
  const columns = summary?.columns || [];
  const previewRows = summary?.preview || [];
  const targetDist = summary?.target_distribution || {};
  const featureCategories = summary?.feature_categories || {};

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    setUploadMessage(null);
    setUploadError(null);

    const formData = new FormData();
    formData.append("file", file);

    const res = await api.uploadDataset(formData);
    setUploading(false);

    if (res.success) {
      setUploadMessage(res.message);
      if (onDatasetReload) onDatasetReload();
    } else {
      setUploadError(res.error || res.message || "Upload validation failed.");
    }
  };

  const handleResetBenchmark = async () => {
    const res = await api.resetDataset();
    if (res.success) {
      setUploadMessage(res.message);
      setUploadError(null);
      if (onDatasetReload) onDatasetReload();
    }
  };

  const filteredColumns = columns.filter((col) => {
    const matchesSearch = col.name.toLowerCase().includes(searchTerm.toLowerCase());
    if (selectedCategory === "all") return matchesSearch;
    const catList = featureCategories[selectedCategory] || [];
    return matchesSearch && catList.includes(col.name);
  });

  const filteredDict = dictionary.filter((feat) => {
    const matchesSearch = feat.name.toLowerCase().includes(searchTerm.toLowerCase());
    if (selectedCategory === "all") return matchesSearch;
    return matchesSearch && feat.category === selectedCategory;
  });

  return (
    <div className="space-y-6">
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-5 border-b border-slate-100">
          <div>
            <h3 className="font-bold text-navy-950 text-lg flex items-center gap-2">
              <Database className="w-5 h-5 text-navy-700" /> Dataset Intelligence & Isolated Exploration
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Active Cohort: <strong>{summary?.dataset_label || "UCI Benchmark"}</strong>. Exploration uploads never overwrite trained benchmark models.
            </p>
          </div>

          <div className="flex items-center space-x-2">
            {summary?.is_custom_upload && (
              <button
                onClick={handleResetBenchmark}
                className="inline-flex items-center space-x-1.5 px-3 py-2 bg-slate-100 hover:bg-slate-200 text-slate-800 text-xs font-semibold rounded-lg border border-slate-300"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset to Benchmark</span>
              </button>
            )}
            <label className="cursor-pointer inline-flex items-center space-x-2 px-4 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg shadow-sm transition-colors">
              <Upload className="w-4 h-4" />
              <span>{uploading ? "Validating..." : "Upload CSV / XLSX"}</span>
              <input
                type="file"
                accept=".csv, .xlsx, .xls"
                onChange={handleFileUpload}
                disabled={uploading}
                className="hidden"
              />
            </label>
          </div>
        </div>

        {uploadMessage && (
          <div className="mt-4 p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-xs text-emerald-900 flex items-center gap-2">
            <CheckCircle className="w-4 h-4 text-emerald-600 shrink-0" />
            <span>{uploadMessage}</span>
          </div>
        )}

        {uploadError && (
          <div className="mt-4 p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0" />
            <span>{uploadError}</span>
          </div>
        )}

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mt-5">
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Records Loaded</div>
            <div className="text-xl font-bold text-navy-950 mt-0.5">{totalRecords.toLocaleString()}</div>
            <div className="text-[11px] text-emerald-600 font-medium">Schema verified</div>
          </div>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Input Features</div>
            <div className="text-xl font-bold text-navy-950 mt-0.5">{summary?.total_features ?? 36} Attributes</div>
            <div className="text-[11px] text-slate-500">3 Temporal Checkpoints</div>
          </div>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Missing Cells</div>
            <div className="text-xl font-bold text-emerald-600 mt-0.5">
              {summary?.audit_summary?.schema_integrity?.total_missing_cells ?? 0}
            </div>
            <div className="text-[11px] text-slate-500">Exact duplicates: {summary?.audit_summary?.schema_integrity?.exact_duplicate_rows ?? 0}</div>
          </div>
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-100">
            <div className="text-[11px] font-medium text-slate-500 uppercase">Target Classes</div>
            <div className="text-xl font-bold text-navy-950 mt-0.5">3 Outcomes</div>
            <div className="text-[11px] text-slate-500">Dropout, Enrolled, Graduate</div>
          </div>
        </div>
      </div>

      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
        <h4 className="font-bold text-navy-950 text-sm mb-3">Target Class Distribution</h4>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {["Graduate", "Dropout", "Enrolled"].map((cls) => {
            const clsData = targetDist[cls] || { count: 0, percentage: 0 };
            const style =
              cls === "Graduate"
                ? "border-emerald-200 bg-emerald-50/50 text-emerald-950"
                : cls === "Dropout"
                ? "border-rose-200 bg-rose-50/50 text-rose-950"
                : "border-amber-200 bg-amber-50/50 text-amber-950";
            return (
              <div key={cls} className={`p-3 rounded-lg border ${style}`}>
                <div className="flex justify-between items-center text-xs">
                  <span className="font-semibold">{cls}</span>
                  <span className="font-bold">{clsData.percentage}%</span>
                </div>
                <div className="text-lg font-bold mt-1">
                  {clsData.count.toLocaleString()} <span className="text-xs font-normal text-slate-600">students</span>
                </div>
              </div>
            );
          })}
        </div>

        {correlations.length > 0 && (
          <div className="mt-4 pt-4 border-t border-slate-100">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-bold text-navy-950">Top Indicators (Point-Biserial Correlation: Graduate vs Dropout)</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 text-xs">
              {correlations.slice(0, 6).map((c) => (
                <div key={c.feature} className="p-2.5 rounded-lg bg-slate-50 border border-slate-200 flex items-center justify-between">
                  <span className="font-medium text-slate-700 truncate mr-2" title={c.feature}>{c.feature}</span>
                  <span className={`px-2 py-0.5 rounded text-[11px] font-bold shrink-0 ${c.correlation > 0 ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"}`}>
                    {c.correlation > 0 ? `+${c.correlation}` : c.correlation}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="p-4 border-b border-slate-200 flex flex-col md:flex-row md:items-center justify-between gap-3 bg-slate-50/60">
          <div className="flex flex-wrap items-center gap-2">
            {[
              { id: "preview", label: "Data Preview (15 Rows)", icon: Eye },
              { id: "schema", label: `Feature Schema (${columns.length})`, icon: ListFilter },
              { id: "dictionary", label: `Authoritative Data Dictionary (${dictionary.length})`, icon: BookOpen },
            ].map((t) => {
              const Icon = t.icon;
              return (
                <button
                  key={t.id}
                  onClick={() => setActiveTabSub(t.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors ${
                    activeTabSub === t.id
                      ? "bg-navy-900 text-white shadow-sm"
                      : "bg-white text-slate-700 hover:bg-slate-100 border border-slate-200"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 inline mr-1.5" /> {t.label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center space-x-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2" />
              <input
                type="text"
                placeholder="Search attributes..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="pl-8 pr-3 py-1 text-xs border border-slate-300 rounded-lg bg-white w-44"
              />
            </div>

            <select
              value={selectedCategory}
              onChange={(e) => setSelectedCategory(e.target.value)}
              className="py-1 px-2.5 text-xs border border-slate-300 rounded-lg bg-white text-slate-700"
            >
              <option value="all">All Categories</option>
              <option value="academic">Academic</option>
              <option value="demographic">Demographic</option>
              <option value="socio_economic">Socio-Economic</option>
              <option value="financial">Financial</option>
              <option value="macro_economic">Macro-Economic</option>
            </select>
          </div>
        </div>

        {activeTabSub === "preview" && (
          <div className="overflow-x-auto max-h-[500px]">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="bg-slate-100 text-slate-700 uppercase font-semibold text-[10px] tracking-wider sticky top-0 z-10 border-b border-slate-200">
                <tr>
                  <th className="p-3 border-r border-slate-200">#</th>
                  {filteredColumns.map((c) => (
                    <th key={c.name} className="p-3 border-r border-slate-200 whitespace-nowrap">
                      {c.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-800 font-mono">
                {previewRows.map((row, idx) => (
                  <tr key={idx} className="hover:bg-blue-50/40">
                    <td className="p-3 border-r border-slate-100 text-slate-400 font-sans font-medium">{idx + 1}</td>
                    {filteredColumns.map((c) => (
                      <td key={c.name} className="p-3 border-r border-slate-100 whitespace-nowrap">
                        {row[c.name] !== null && row[c.name] !== undefined ? String(row[c.name]) : "-"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {activeTabSub === "schema" && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="bg-slate-100 text-slate-700 uppercase font-semibold text-[10px] border-b border-slate-200">
                <tr>
                  <th className="p-3">Attribute Name</th>
                  <th className="p-3">Data Type</th>
                  <th className="p-3">Missing</th>
                  <th className="p-3">Min</th>
                  <th className="p-3">Max</th>
                  <th className="p-3">Mean</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-800">
                {filteredColumns.map((col) => (
                  <tr key={col.name} className="hover:bg-slate-50">
                    <td className="p-3 font-medium text-navy-950">{col.name}</td>
                    <td className="p-3 font-mono text-slate-500">{col.dtype}</td>
                    <td className="p-3 text-emerald-600 font-medium">{col.missing_count}</td>
                    <td className="p-3">{col.min ?? "-"}</td>
                    <td className="p-3">{col.max ?? "-"}</td>
                    <td className="p-3 font-semibold">{col.mean ?? "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {activeTabSub === "dictionary" && (
          <div className="overflow-x-auto max-h-[500px]">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="bg-slate-100 text-slate-700 uppercase font-semibold text-[10px] sticky top-0 border-b border-slate-200">
                <tr>
                  <th className="p-3">Feature</th>
                  <th className="p-3">Type</th>
                  <th className="p-3">Checkpoint</th>
                  <th className="p-3">Sensitive</th>
                  <th className="p-3">Bounds</th>
                  <th className="p-3">Description</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredDict.map((f) => (
                  <tr key={f.name} className="hover:bg-slate-50">
                    <td className="p-3 font-bold text-navy-950">{f.name}</td>
                    <td className="p-3 font-mono text-[11px]">{f.type}</td>
                    <td className="p-3">{f.checkpoint}</td>
                    <td className="p-3">
                      {f.sensitive ? (
                        <span className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 text-[10px] font-bold">Sensitive</span>
                      ) : (
                        <span className="text-slate-400">No</span>
                      )}
                    </td>
                    <td className="p-3 font-mono text-[11px]">[{f.min}, {f.max}]</td>
                    <td className="p-3 text-slate-600 max-w-md">{f.description}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
