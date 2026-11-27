/**
 * Centralized API service connecting the React frontend to the Flask REST backend.
 * Uses environment-configured VITE_API_BASE_URL and injects Bearer auth tokens automatically.
 */

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:5000/api";
const TOKEN_STORAGE_KEY = "edss_auth_token";

export function getStoredToken() {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token) {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

async function request(endpoint, options = {}) {
  const token = getStoredToken();
  try {
    const res = await fetch(`${API_BASE}${endpoint}`, {
      ...options,
      headers: {
        ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...options.headers,
      },
    });

    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      return {
        success: false,
        status: res.status,
        error: data.error || data.message || `Request failed with status ${res.status}`,
        ...data,
      };
    }
    return data;
  } catch (err) {
    return {
      success: false,
      status: 0,
      error: `Network error (${err?.message || "unreachable"}): Unable to connect to backend at ${API_BASE}.`,
    };
  }
}

export const api = {
  getApiBase: () => API_BASE,
  getHealth: () => request("/health"),
  login: (username, password) =>
    request("/auth/login", { method: "POST", body: JSON.stringify({ username, password }) }),
  getMe: () => request("/auth/me"),
  getDemoStatus: () => request("/auth/demo-status"),

  // Dataset Intelligence
  getDatasetSummary: () => request("/dataset/summary"),
  getSampleStudents: (count = 6) => request(`/dataset/samples?count=${count}`),
  getFeatureCorrelations: () => request("/dataset/correlations"),
  getDataDictionary: () => request("/dataset/dictionary"),
  resetDataset: () => request("/dataset/reset", { method: "POST" }),
  uploadDataset: (formData) => request("/dataset/upload", { method: "POST", body: formData }),

  // Clustering & Cohort Analytics
  trainClustering: (nClusters = 3, features = null) =>
    request("/clustering/train", { method: "POST", body: JSON.stringify({ n_clusters: nClusters, features }) }),
  getClusteringResults: () => request("/clustering/results"),
  getClusteringBenchmark: () => request("/clustering/benchmark"),

  // Multi-Stage Supervised Models, Registry, Batch & What-If
  getModelsComparison: () => request("/models/comparison"),
  getExperimentsReport: () => request("/models/experiments"),
  getModelRegistry: () => request("/models/registry"),
  getGlobalExplainability: (checkpoint = "semester_2") =>
    request(`/models/explain/global?checkpoint=${encodeURIComponent(checkpoint)}`),
  predictModel: (features, model = "auto", checkpoint = "semester_2", studentId = null, saveToHistory = true) =>
    request("/models/predict", {
      method: "POST",
      body: JSON.stringify({
        features,
        model,
        checkpoint,
        student_id: studentId,
        save_to_history: saveToHistory,
      }),
    }),
  predictBatch: (formData) => request("/models/predict/batch", { method: "POST", body: formData }),
  compareStudentModels: (features, checkpoint = "semester_2") =>
    request("/models/compare-student", { method: "POST", body: JSON.stringify({ features, checkpoint }) }),
  runWhatIf: (baselineFeatures, modifiedFeatures, checkpoint = "semester_2", model = "auto") =>
    request("/models/what-if", {
      method: "POST",
      body: JSON.stringify({
        baseline_features: baselineFeatures,
        modified_features: modifiedFeatures,
        checkpoint,
        model,
      }),
    }),

  // K-Star
  getKStarStatus: () => request("/kstar/status"),
  trainKStar: () => request("/kstar/train", { method: "POST" }),
  getModelMetrics: () => request("/model/metrics"),
  getRecentPredictions: () => request("/predictions/recent"),

  // Student Management & Interventions (Protected)
  getStudents: (params = {}) => {
    const qs = new URLSearchParams(params).toString();
    return request(`/students${qs ? `?${qs}` : ""}`);
  },
  createStudent: (payload) =>
    request("/students", { method: "POST", body: JSON.stringify(payload) }),
  getStudentDetail: (id) => request(`/students/${id}`),
  assessStudent: (id, checkpoint = "semester_2", model = "auto") =>
    request(`/students/${id}/predict`, { method: "POST", body: JSON.stringify({ checkpoint, model }) }),
  recordStudentOutcome: (id, observedOutcome) =>
    request(`/students/${id}/outcome`, {
      method: "POST",
      body: JSON.stringify({ observed_outcome: observedOutcome }),
    }),
  getEarlyWarningSummary: () => request("/early-warning/summary"),
  getInterventions: (status = "all") => request(`/interventions?status=${encodeURIComponent(status)}`),
  createIntervention: (payload) =>
    request("/interventions", { method: "POST", body: JSON.stringify(payload) }),
  updateIntervention: (id, payload) =>
    request(`/interventions/${id}`, { method: "PATCH", body: JSON.stringify(payload) }),

  // Institutional Column Mapping & Scale Metadata
  getMappingTemplate: () => request("/dataset/mapping-template"),

  // Administration & Monitoring
  getMonitoring: () => request("/admin/monitoring"),
  promoteModel: (checkpoint, modelKey, reason = "Admin selection") =>
    request("/admin/models/promote", {
      method: "POST",
      body: JSON.stringify({ checkpoint, model_key: modelKey, reason }),
    }),
  rollbackModel: (checkpoint, reason = "Admin rollback") =>
    request("/admin/models/rollback", {
      method: "POST",
      body: JSON.stringify({ checkpoint, reason }),
    }),
  updateThresholds: (moderateRisk, highRisk) =>
    request("/admin/thresholds", {
      method: "POST",
      body: JSON.stringify({ moderate_risk: moderateRisk, high_risk: highRisk }),
    }),
  getAdminUsers: () => request("/admin/users"),
  createAdminUser: (payload) =>
    request("/admin/users", { method: "POST", body: JSON.stringify(payload) }),
  updateAdminUserStatus: (id, isActive) =>
    request(`/admin/users/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ is_active: isActive }),
    }),
};
