import React, { useState, useEffect, useCallback } from "react";
import { Activity, Shield, Lock, Sliders, RefreshCw, CheckCircle2, RotateCcw, Users, UserPlus } from "lucide-react";
import { api } from "../services/api";
import StatCard from "../components/StatCard";

export default function AdminMonitoring({ user, onRequireLogin }) {
  const [monitoring, setMonitoring] = useState(null);
  const [registry, setRegistry] = useState(null);
  const [users, setUsers] = useState([]);
  const [modThresh, setModThresh] = useState(0.30);
  const [highThresh, setHighThresh] = useState(0.50);
  const [promoteCp, setPromoteCp] = useState("semester_2");
  const [promoteModel, setPromoteModel] = useState("hist_gradient_boosting");
  const [newUsername, setNewUsername] = useState("");
  const [newFullName, setNewFullName] = useState("");
  const [newEmail, setNewEmail] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [newRole, setNewRole] = useState("advisor");
  const [msg, setMsg] = useState(null);
  const [error, setError] = useState(null);

  const loadAll = useCallback(async () => {
    if (!user) return;
    const isAdmin = user.role === "admin";
    const [monRes, regRes, usrRes] = await Promise.all([
      api.getMonitoring(),
      api.getModelRegistry(),
      isAdmin ? api.getAdminUsers() : Promise.resolve({ success: false }),
    ]);
    if (monRes.success) {
      setMonitoring(monRes.data);
      setModThresh(monRes.data.thresholds?.moderate_risk ?? 0.30);
      setHighThresh(monRes.data.thresholds?.high_risk ?? 0.50);
    }
    if (regRes.success) setRegistry(regRes.data);
    if (usrRes.success) setUsers(usrRes.data || []);
  }, [user]);

  useEffect(() => {
    if (!user) return;
    let active = true;
    const isAdmin = user.role === "admin";
    Promise.all([
      api.getMonitoring(),
      api.getModelRegistry(),
      isAdmin ? api.getAdminUsers() : Promise.resolve({ success: false }),
    ]).then(([monRes, regRes, usrRes]) => {
      if (!active) return;
      if (monRes.success) {
        setMonitoring(monRes.data);
        setModThresh(monRes.data.thresholds?.moderate_risk ?? 0.30);
        setHighThresh(monRes.data.thresholds?.high_risk ?? 0.50);
      }
      if (regRes.success) setRegistry(regRes.data);
      if (usrRes.success) setUsers(usrRes.data || []);
    });
    return () => {
      active = false;
    };
  }, [user]);

  const handleUpdateThresholds = async (e) => {
    e.preventDefault();
    setMsg(null);
    setError(null);
    const res = await api.updateThresholds(Number(modThresh), Number(highThresh));
    if (res.success) {
      setMsg(`Risk thresholds updated: Moderate >= ${res.data.moderate_risk}, High >= ${res.data.high_risk}.`);
      loadAll();
    } else {
      setError(res.error || "Failed to update thresholds.");
    }
  };

  const handlePromoteModel = async (e) => {
    e.preventDefault();
    setMsg(null);
    setError(null);
    const res = await api.promoteModel(promoteCp, promoteModel, "Registry governance UI promotion");
    if (res.success) {
      setMsg(`Active model for '${res.data.checkpoint}' switched to '${res.data.active_model}'.`);
      loadAll();
    } else {
      setError(res.error || "Failed to promote model.");
    }
  };

  const handleRollbackModel = async () => {
    setMsg(null);
    setError(null);
    const res = await api.rollbackModel(promoteCp, "Registry governance UI rollback");
    if (res.success) {
      setMsg(`Rolled back checkpoint '${res.data.checkpoint}' to '${res.data.active_model}'.`);
      loadAll();
    } else {
      setError(res.error || "Rollback failed.");
    }
  };

  const handleCreateUser = async (e) => {
    e.preventDefault();
    setMsg(null);
    setError(null);
    const res = await api.createAdminUser({
      username: newUsername.trim(),
      full_name: newFullName.trim(),
      email: newEmail.trim(),
      password: newPassword,
      role: newRole,
    });
    if (res.success && res.data) {
      setMsg(`Created user '${res.data.username}' with role '${res.data.role}'.`);
      setNewUsername("");
      setNewFullName("");
      setNewEmail("");
      setNewPassword("");
      loadAll();
    } else {
      setError(res.error || "Failed to create user account.");
    }
  };

  const handleToggleUserStatus = async (targetUser) => {
    setMsg(null);
    setError(null);
    const res = await api.updateAdminUserStatus(targetUser.id, !targetUser.is_active);
    if (res.success) {
      setMsg(`Updated user '${targetUser.username}' active status.`);
      loadAll();
    } else {
      setError(res.error || "Failed to toggle user status.");
    }
  };

  if (!user) {
    return (
      <div className="bg-white p-10 rounded-xl border border-slate-200 shadow-sm text-center space-y-4">
        <Lock className="w-10 h-10 text-navy-700 mx-auto" />
        <h3 className="text-base font-bold text-navy-950">Authentication Required</h3>
        <p className="text-xs text-slate-600 max-w-md mx-auto">
          Operational telemetry, drift monitoring, and model registry controls require Advisor or Admin authentication.
        </p>
        <button
          onClick={onRequireLogin}
          className="px-4 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg"
        >
          Sign In
        </button>
      </div>
    );
  }

  const op = monitoring?.operational || {};
  const outcomeTracking = op.observed_outcome_tracking || {};

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
        <StatCard title="Logged Predictions" value={op.total_predictions_logged ?? 0} subtitle="SQLite audit log" color="blue" />
        <StatCard title="Avg Latency" value={`${op.avg_latency_ms ?? 0} ms`} subtitle={`P95: ${op.p95_latency_ms ?? 0} ms`} color="emerald" />
        <StatCard title="Avg Missing Fields" value={op.avg_missing_features ?? 0} subtitle="Per prediction query" color="amber" />
        <StatCard
          title="Observed Accuracy"
          value={
            outcomeTracking.observed_accuracy_pct !== null && outcomeTracking.observed_accuracy_pct !== undefined
              ? `${outcomeTracking.observed_accuracy_pct}%`
              : "Pending"
          }
          subtitle={`${outcomeTracking.evaluated_students_count ?? 0} recorded outcomes`}
          color="blue"
        />
        <StatCard
          title="Cohort Drift Status"
          value={monitoring?.dataset_drift?.drift_detected ? "Shift Flagged" : "Nominal"}
          subtitle={monitoring?.dataset_drift?.status || "Benchmark active"}
          color={monitoring?.dataset_drift?.drift_detected ? "rose" : "purple"}
        />
      </div>

      {msg && (
        <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-xs text-emerald-900 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{msg}</span>
        </div>
      )}
      {error && (
        <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900">{error}</div>
      )}

      {user.role === "admin" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <form onSubmit={handlePromoteModel} className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <h4 className="font-bold text-navy-950 text-sm flex items-center gap-2">
              <Shield className="w-4 h-4 text-navy-700" /> Active Model Governance (Promote / Rollback)
            </h4>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Checkpoint</label>
                <select
                  value={promoteCp}
                  onChange={(e) => setPromoteCp(e.target.value)}
                  className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
                >
                  <option value="admission">Stage A: admission</option>
                  <option value="semester_1">Stage B: semester_1</option>
                  <option value="semester_2">Stage C: semester_2</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Model Candidate</label>
                <select
                  value={promoteModel}
                  onChange={(e) => setPromoteModel(e.target.value)}
                  className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg bg-white"
                >
                  <option value="hist_gradient_boosting">HistGradientBoosting</option>
                  <option value="stacking_ensemble">Stacking Ensemble</option>
                  <option value="soft_voting_ensemble">Soft Voting Ensemble</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="logistic_regression">Logistic Regression</option>
                  <option value="decision_tree">Decision Tree</option>
                </select>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button type="submit" className="px-4 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg">
                Update Active Checkpoint Model
              </button>
              <button
                type="button"
                onClick={handleRollbackModel}
                className="inline-flex items-center gap-1.5 px-3 py-2 bg-slate-100 hover:bg-slate-200 text-navy-900 text-xs font-semibold rounded-lg border border-slate-300"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Rollback Previous
              </button>
            </div>
          </form>

          <form onSubmit={handleUpdateThresholds} className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
            <h4 className="font-bold text-navy-950 text-sm flex items-center gap-2">
              <Sliders className="w-4 h-4 text-navy-700" /> Calibrated Risk Tier Thresholds
            </h4>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">Moderate Risk Cutoff (0-1)</label>
                <input
                  type="number"
                  step="0.05"
                  min={0.1}
                  max={0.8}
                  value={modThresh}
                  onChange={(e) => setModThresh(e.target.value)}
                  className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">High Risk Cutoff (0-1)</label>
                <input
                  type="number"
                  step="0.05"
                  min={0.2}
                  max={0.9}
                  value={highThresh}
                  onChange={(e) => setHighThresh(e.target.value)}
                  className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg"
                />
              </div>
            </div>
            <button type="submit" className="px-4 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg">
              Apply Risk Cutoffs
            </button>
          </form>
        </div>
      )}

      {user.role === "admin" && (
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
          <h4 className="font-bold text-navy-950 text-sm flex items-center gap-2">
            <Users className="w-4 h-4 text-navy-700" /> Authorized User Accounts & RBAC Management
          </h4>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="overflow-x-auto max-h-60">
              <table className="w-full text-left text-xs border-collapse border border-slate-200">
                <thead className="bg-slate-100 text-slate-700 font-semibold text-[11px]">
                  <tr>
                    <th className="p-2">Username</th>
                    <th className="p-2">Role</th>
                    <th className="p-2">Status</th>
                    <th className="p-2">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {users.map((u) => (
                    <tr key={u.id}>
                      <td className="p-2 font-bold text-navy-950">{u.username}</td>
                      <td className="p-2 capitalize">{u.role}</td>
                      <td className="p-2">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                            u.is_active ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"
                          }`}
                        >
                          {u.is_active ? "Active" : "Disabled"}
                        </span>
                      </td>
                      <td className="p-2">
                        <button
                          type="button"
                          disabled={u.username === user.username}
                          onClick={() => handleToggleUserStatus(u)}
                          className="px-2 py-0.5 text-[11px] font-semibold bg-slate-100 hover:bg-slate-200 border border-slate-300 rounded disabled:opacity-40"
                        >
                          {u.is_active ? "Disable" : "Enable"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <form onSubmit={handleCreateUser} className="space-y-3 p-4 bg-slate-50 border border-slate-200 rounded-xl text-xs">
              <div className="font-bold text-navy-950 flex items-center gap-1.5">
                <UserPlus className="w-3.5 h-3.5" /> Create Advisor / Admin Account
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <input
                  type="text"
                  placeholder="Username"
                  value={newUsername}
                  onChange={(e) => setNewUsername(e.target.value)}
                  className="px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white"
                  required
                />
                <input
                  type="text"
                  placeholder="Full Name"
                  value={newFullName}
                  onChange={(e) => setNewFullName(e.target.value)}
                  className="px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white"
                  required
                />
                <input
                  type="email"
                  placeholder="Email address"
                  value={newEmail}
                  onChange={(e) => setNewEmail(e.target.value)}
                  className="px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white"
                  required
                />
                <input
                  type="password"
                  placeholder="Password (min 8 chars)"
                  minLength={8}
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  className="px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white"
                  required
                />
                <select
                  value={newRole}
                  onChange={(e) => setNewRole(e.target.value)}
                  className="col-span-2 px-2.5 py-1.5 border border-slate-300 rounded-lg bg-white"
                >
                  <option value="advisor">Advisor (Standard)</option>
                  <option value="admin">Admin (Governance)</option>
                </select>
              </div>
              <button type="submit" className="px-4 py-1.5 bg-navy-900 hover:bg-navy-800 text-white rounded-lg font-semibold">
                Create User Account
              </button>
            </form>
          </div>
        </div>
      )}

      {/* Registry Active Checkpoints & Audit Log */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
        <div className="flex items-center justify-between">
          <h4 className="font-bold text-navy-950 text-sm flex items-center gap-2">
            <Activity className="w-4 h-4 text-navy-700" /> Recent System Audit Events
          </h4>
          <button
            onClick={loadAll}
            className="inline-flex items-center gap-1 px-2.5 py-1 bg-slate-100 border border-slate-200 rounded text-[11px] font-semibold"
          >
            <RefreshCw className="w-3 h-3" /> Refresh
          </button>
        </div>

        <div className="text-xs text-slate-600">
          Active Registry Mapping:{" "}
          <code className="bg-slate-100 px-2 py-0.5 rounded">
            {JSON.stringify(registry?.manifest?.active_models_by_checkpoint || {})}
          </code>
        </div>

        <div className="overflow-x-auto max-h-72">
          <table className="w-full text-left text-xs border-collapse">
            <thead className="bg-slate-100 text-slate-700 font-semibold text-[11px]">
              <tr>
                <th className="p-2.5">Timestamp</th>
                <th className="p-2.5">Actor</th>
                <th className="p-2.5">Action</th>
                <th className="p-2.5">Resource</th>
                <th className="p-2.5">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(op.recent_audit_events || []).map((ev) => (
                <tr key={ev.id} className="hover:bg-slate-50">
                  <td className="p-2.5 text-slate-500 text-[11px]">{ev.created_at}</td>
                  <td className="p-2.5 font-semibold">{ev.actor}</td>
                  <td className="p-2.5 font-mono text-[11px] text-navy-800">{ev.action}</td>
                  <td className="p-2.5">{ev.resource_type} #{ev.resource_id}</td>
                  <td className="p-2.5 text-slate-500 font-mono text-[10px]">{JSON.stringify(ev.details)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
