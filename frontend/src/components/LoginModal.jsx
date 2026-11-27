import React, { useState, useEffect } from "react";
import { Lock, X, ShieldCheck, UserCheck } from "lucide-react";
import { api } from "../services/api";

export default function LoginModal({ isOpen, onClose, onLoginSuccess }) {
  const [username, setUsername] = useState("advisor");
  const [password, setPassword] = useState("");
  const [demoInfo, setDemoInfo] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!isOpen) return;
    api.getDemoStatus().then((res) => {
      if (res.success) setDemoInfo(res);
    });
  }, [isOpen]);

  if (!isOpen) return null;

  const submitLogin = async (u, p) => {
    setLoading(true);
    setError(null);
    const res = await api.login(u, p);
    setLoading(false);
    if (res.success && res.token) {
      onLoginSuccess(res.token, res.user);
      onClose();
    } else {
      setError(res.error || "Authentication failed.");
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    submitLogin(username, password);
  };

  const handleDemoLogin = (roleUser) => {
    const defaultPw = roleUser === "admin" ? "Admin@Demo2026" : "Advisor@Demo2026";
    setUsername(roleUser);
    setPassword(defaultPw);
    submitLogin(roleUser, defaultPw);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 p-4">
      <div className="bg-white rounded-xl border border-slate-200 shadow-2xl max-w-md w-full overflow-hidden">
        <div className="bg-navy-900 text-white px-5 py-4 flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <Lock className="w-4 h-4 text-blue-300" />
            <h3 className="font-bold text-sm">Institutional Advisor & Admin Sign-In</h3>
          </div>
          <button onClick={onClose} className="text-slate-300 hover:text-white" aria-label="Close login modal">
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-5 space-y-4">
          <p className="text-xs text-slate-600">
            Student records, intervention plans, and model governance controls require role-authenticated access.
          </p>

          {error && (
            <div className="p-2.5 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800">
              {error}
            </div>
          )}

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Username</label>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-navy-600"
              required
            />
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">Password</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 rounded-lg focus:outline-none focus:ring-1 focus:ring-navy-600"
              required
            />
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg transition-colors disabled:opacity-50"
          >
            {loading ? "Signing In..." : "Sign In"}
          </button>

          {demoInfo?.demo_auth_enabled && (
            <div className="pt-3 border-t border-slate-200 space-y-2">
              <div className="text-[11px] font-semibold text-slate-500 uppercase">
                Quick Demo Access (Non-Production)
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => handleDemoLogin("advisor")}
                  className="flex items-center justify-center gap-1.5 py-2 px-3 bg-blue-50 hover:bg-blue-100 text-navy-900 border border-blue-200 rounded-lg text-xs font-semibold"
                >
                  <UserCheck className="w-3.5 h-3.5 text-navy-700" /> Demo Advisor
                </button>
                <button
                  type="button"
                  onClick={() => handleDemoLogin("admin")}
                  className="flex items-center justify-center gap-1.5 py-2 px-3 bg-slate-100 hover:bg-slate-200 text-navy-900 border border-slate-300 rounded-lg text-xs font-semibold"
                >
                  <ShieldCheck className="w-3.5 h-3.5 text-navy-700" /> Demo Admin
                </button>
              </div>
            </div>
          )}
        </form>
      </div>
    </div>
  );
}
