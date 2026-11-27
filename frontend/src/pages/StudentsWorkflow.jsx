import React, { useState, useEffect, useCallback } from "react";
import {
  ClipboardCheck,
  Search,
  AlertTriangle,
  CheckCircle2,
  FileText,
  Plus,
  Lock,
  RefreshCw,
  UserPlus,
} from "lucide-react";
import { api } from "../services/api";
import StatCard from "../components/StatCard";

export default function StudentsWorkflow({ user, onRequireLogin }) {
  const [students, setStudents] = useState([]);
  const [summary, setSummary] = useState(null);
  const [interventions, setInterventions] = useState([]);
  const [selectedStudent, setSelectedStudent] = useState(null);
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("all");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [actionMsg, setActionMsg] = useState(null);

  const [newPlanText, setNewPlanText] = useState("");
  const [newCategory, setNewCategory] = useState("academic");
  const [newNotes, setNewNotes] = useState("");

  const [showCreateForm, setShowCreateForm] = useState(false);
  const [studentForm, setStudentForm] = useState({
    student_code: "",
    department: "Computer Science",
    course_code: 9119,
    admission_grade: 128.0,
    age_at_enrollment: 19,
    scholarship_holder: 0,
    tuition_up_to_date: 1,
    debtor: 0,
  });
  const [assessCheckpoint, setAssessCheckpoint] = useState("semester_2");
  const [outcomeChoice, setOutcomeChoice] = useState("Enrolled");
  const [savingOutcome, setSavingOutcome] = useState(false);

  const loadData = useCallback(async () => {
    if (!user) return;
    setLoading(true);
    setError(null);
    const [stuRes, ewRes, ivRes] = await Promise.all([
      api.getStudents({ search, risk_level: riskFilter }),
      api.getEarlyWarningSummary(),
      api.getInterventions("all"),
    ]);
    setLoading(false);
    if (stuRes.success) setStudents(stuRes.data || []);
    else setError(stuRes.error);
    if (ewRes.success) setSummary(ewRes.data);
    if (ivRes.success) setInterventions(ivRes.data || []);
  }, [user, search, riskFilter]);

  useEffect(() => {
    if (!user) return;
    let active = true;
    Promise.all([
      api.getStudents({ search, risk_level: riskFilter }),
      api.getEarlyWarningSummary(),
      api.getInterventions("all"),
    ]).then(([stuRes, ewRes, ivRes]) => {
      if (!active) return;
      setLoading(false);
      if (stuRes.success) setStudents(stuRes.data || []);
      else setError(stuRes.error);
      if (ewRes.success) setSummary(ewRes.data);
      if (ivRes.success) setInterventions(ivRes.data || []);
    });
    return () => {
      active = false;
    };
  }, [user, search, riskFilter]);

  const openStudentDetail = async (id) => {
    const res = await api.getStudentDetail(id);
    if (res.success) {
      setSelectedStudent(res.data);
      setOutcomeChoice(res.data?.student?.observed_outcome || "Enrolled");
    }
  };

  const handleAssessStudent = async (id) => {
    setError(null);
    const res = await api.assessStudent(id, assessCheckpoint, "auto");
    if (res.success) {
      setActionMsg(`Completed ${assessCheckpoint} risk assessment for student #${id}.`);
      await openStudentDetail(id);
      await loadData();
    } else {
      setError(res.error || "Assessment failed.");
    }
  };

  const handleCreateStudent = async (e) => {
    e.preventDefault();
    setError(null);
    setActionMsg(null);
    const code = studentForm.student_code.trim() || `DEMO-STU-${String(Date.now()).slice(-4)}`;
    const admGrade = Number(studentForm.admission_grade);
    const age = Number(studentForm.age_at_enrollment);
    const schol = Number(studentForm.scholarship_holder);
    const tuition = Number(studentForm.tuition_up_to_date);
    const debtor = Number(studentForm.debtor);
    const res = await api.createStudent({
      student_code: code,
      display_label: code,
      department: studentForm.department.trim() || "General",
      course_code: Number(studentForm.course_code),
      admission_grade: admGrade,
      age_at_enrollment: age,
      scholarship_holder: schol === 1,
      tuition_up_to_date: tuition === 1,
      debtor: debtor === 1,
      checkpoint: "admission",
      features: {
        "Admission grade": admGrade,
        "Previous qualification (grade)": admGrade,
        "Age at enrollment": age,
        "Scholarship holder": schol,
        "Tuition fees up to date": tuition,
        Debtor: debtor,
        Course: Number(studentForm.course_code),
      },
      is_demo: true,
    });
    if (res.success && res.data) {
      setShowCreateForm(false);
      setStudentForm((prev) => ({ ...prev, student_code: "" }));
      setActionMsg(`Created demo student profile ${res.data.student_code}.`);
      await loadData();
      await openStudentDetail(res.data.id);
    } else {
      setError(res.error || "Failed to create student record.");
    }
  };

  const handleRecordOutcome = async () => {
    if (!selectedStudent?.student?.id) return;
    setSavingOutcome(true);
    setError(null);
    const res = await api.recordStudentOutcome(selectedStudent.student.id, outcomeChoice);
    setSavingOutcome(false);
    if (res.success) {
      setActionMsg(`Recorded observed outcome '${outcomeChoice}' for ${selectedStudent.student.student_code}.`);
      await openStudentDetail(selectedStudent.student.id);
      await loadData();
    } else {
      setError(res.error || "Failed to record observed outcome.");
    }
  };

  const handleCreateIntervention = async (e) => {
    e.preventDefault();
    if (!selectedStudent?.student?.id || !newPlanText.trim()) return;
    const res = await api.createIntervention({
      student_id: selectedStudent.student.id,
      category: newCategory,
      action_plan: newPlanText.trim(),
      advisor_notes: newNotes.trim() || null,
    });
    if (res.success) {
      setNewPlanText("");
      setNewNotes("");
      await openStudentDetail(selectedStudent.student.id);
      await loadData();
    }
  };

  const handleReviewIntervention = async (id, reviewStatus, intStatus) => {
    await api.updateIntervention(id, {
      advisor_review_status: reviewStatus,
      intervention_status: intStatus,
    });
    if (selectedStudent?.student?.id) await openStudentDetail(selectedStudent.student.id);
    await loadData();
  };

  const openReport = async (studentId) => {
    const token = localStorage.getItem("edss_auth_token");
    const url = `${api.getApiBase()}/reports/student/${studentId}.html`;
    const res = await fetch(url, { headers: { Authorization: `Bearer ${token}` } });
    if (res.ok) {
      const htmlText = await res.text();
      const win = window.open("", "_blank");
      if (win) {
        win.document.write(htmlText);
        win.document.close();
      }
    }
  };

  const downloadPdfReport = async (studentId) => {
    const token = localStorage.getItem("edss_auth_token");
    const url = `${api.getApiBase()}/reports/student/${studentId}.pdf`;
    const res = await fetch(url, { headers: { Authorization: `Bearer ${token}` } });
    if (res.ok) {
      const blob = await res.blob();
      const blobUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = blobUrl;
      a.download = `student_support_report_${studentId}.pdf`;
      a.click();
      URL.revokeObjectURL(blobUrl);
    }
  };

  if (!user) {
    return (
      <div className="bg-white p-10 rounded-xl border border-slate-200 shadow-sm text-center space-y-4">
        <Lock className="w-10 h-10 text-navy-700 mx-auto" />
        <h3 className="text-base font-bold text-navy-950">Advisor Authentication Required</h3>
        <p className="text-xs text-slate-600 max-w-md mx-auto">
          Student records, risk reviews, and support intervention workflows require an authenticated Advisor or Admin session.
        </p>
        <button
          onClick={onRequireLogin}
          className="px-4 py-2 bg-navy-900 hover:bg-navy-800 text-white text-xs font-semibold rounded-lg"
        >
          Sign In as Advisor / Admin
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="bg-blue-50 border border-blue-200 rounded-xl p-3.5 text-xs text-navy-900 flex flex-wrap items-center justify-between gap-2">
        <span>
          <strong>Demonstration Institutional Cohort:</strong> Records below use synthetic IDs (`DEMO-STU-*`) seeded from anonymized UCI attribute patterns for workflow validation.
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowCreateForm((prev) => !prev)}
            className="inline-flex items-center gap-1 px-2.5 py-1 bg-navy-900 hover:bg-navy-800 text-white rounded text-[11px] font-semibold"
          >
            <UserPlus className="w-3 h-3" /> {showCreateForm ? "Cancel" : "Add Demo Student"}
          </button>
          <button
            onClick={loadData}
            disabled={loading}
            className="inline-flex items-center gap-1 px-2.5 py-1 bg-white border border-blue-200 rounded text-[11px] font-semibold"
          >
            <RefreshCw className={`w-3 h-3 ${loading ? "animate-spin" : ""}`} /> Sync
          </button>
        </div>
      </div>

      {showCreateForm && (
        <form onSubmit={handleCreateStudent} className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3 text-xs">
          <div className="font-bold text-navy-950 text-sm">Create New Synthetic Demo Student Record</div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div>
              <label className="block font-semibold text-slate-600 mb-1">Student Code (optional)</label>
              <input
                type="text"
                placeholder="Auto e.g. DEMO-STU-9001"
                value={studentForm.student_code}
                onChange={(e) => setStudentForm((p) => ({ ...p, student_code: e.target.value }))}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg"
              />
            </div>
            <div>
              <label className="block font-semibold text-slate-600 mb-1">Department</label>
              <input
                type="text"
                value={studentForm.department}
                onChange={(e) => setStudentForm((p) => ({ ...p, department: e.target.value }))}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg"
                required
              />
            </div>
            <div>
              <label className="block font-semibold text-slate-600 mb-1">Admission Grade (0–200)</label>
              <input
                type="number"
                step="0.5"
                min={90}
                max={200}
                value={studentForm.admission_grade}
                onChange={(e) => setStudentForm((p) => ({ ...p, admission_grade: e.target.value }))}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg"
                required
              />
            </div>
            <div>
              <label className="block font-semibold text-slate-600 mb-1">Age at Enrollment</label>
              <input
                type="number"
                min={16}
                max={75}
                value={studentForm.age_at_enrollment}
                onChange={(e) => setStudentForm((p) => ({ ...p, age_at_enrollment: e.target.value }))}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg"
                required
              />
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-4 pt-1">
            <label className="inline-flex items-center gap-1.5 font-medium text-slate-700">
              <input
                type="checkbox"
                checked={studentForm.tuition_up_to_date === 1}
                onChange={(e) => setStudentForm((p) => ({ ...p, tuition_up_to_date: e.target.checked ? 1 : 0 }))}
              />
              Tuition Up to Date
            </label>
            <label className="inline-flex items-center gap-1.5 font-medium text-slate-700">
              <input
                type="checkbox"
                checked={studentForm.scholarship_holder === 1}
                onChange={(e) => setStudentForm((p) => ({ ...p, scholarship_holder: e.target.checked ? 1 : 0 }))}
              />
              Scholarship Holder
            </label>
            <label className="inline-flex items-center gap-1.5 font-medium text-slate-700">
              <input
                type="checkbox"
                checked={studentForm.debtor === 1}
                onChange={(e) => setStudentForm((p) => ({ ...p, debtor: e.target.checked ? 1 : 0 }))}
              />
              Debtor Flag
            </label>
            <button type="submit" className="ml-auto px-4 py-1.5 bg-emerald-700 hover:bg-emerald-800 text-white rounded-lg font-semibold">
              Save Student Profile
            </button>
          </div>
        </form>
      )}

      {actionMsg && (
        <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-xs text-emerald-900">{actionMsg}</div>
      )}

      {summary && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <StatCard title="Cohort Students" value={summary.total_students} subtitle="Tracked demo profiles" color="blue" />
          <StatCard title="High Risk Students" value={summary.risk_distribution?.High || 0} subtitle="Require immediate review" color="rose" />
          <StatCard title="Pending Advisor Reviews" value={summary.pending_advisor_reviews} subtitle="Awaiting confirmation" color="amber" />
          <StatCard title="Active Support Plans" value={summary.active_interventions} subtitle={`${summary.completed_interventions} completed`} color="emerald" />
        </div>
      )}

      {error && (
        <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800">{error}</div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Student Roster */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm lg:col-span-2 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="font-bold text-navy-950 text-sm flex items-center gap-2">
              <ClipboardCheck className="w-4 h-4 text-navy-700" /> Early Warning Student Roster
            </h4>
            <div className="flex items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2" />
                <input
                  type="text"
                  placeholder="Search ID or dept..."
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  className="pl-8 pr-2.5 py-1 text-xs border border-slate-300 rounded-lg w-40"
                />
              </div>
              <select
                value={riskFilter}
                onChange={(e) => setRiskFilter(e.target.value)}
                className="py-1 px-2 text-xs border border-slate-300 rounded-lg bg-white"
              >
                <option value="all">All Risk Tiers</option>
                <option value="High">High Risk</option>
                <option value="Moderate">Moderate Risk</option>
                <option value="Low">Low Risk</option>
              </select>
            </div>
          </div>

          <div className="overflow-x-auto max-h-96">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="bg-slate-100 text-slate-700 font-semibold text-[11px] sticky top-0">
                <tr>
                  <th className="p-2.5">Code</th>
                  <th className="p-2.5">Department</th>
                  <th className="p-2.5">Adm Grade</th>
                  <th className="p-2.5">Dropout Prob</th>
                  <th className="p-2.5">Risk Tier</th>
                  <th className="p-2.5">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {students.map((s) => (
                  <tr
                    key={s.id}
                    onClick={() => openStudentDetail(s.id)}
                    className={`cursor-pointer hover:bg-blue-50/40 ${
                      selectedStudent?.student?.id === s.id ? "bg-blue-50" : ""
                    }`}
                  >
                    <td className="p-2.5 font-bold text-navy-950">{s.student_code}</td>
                    <td className="p-2.5 text-slate-600">{s.department}</td>
                    <td className="p-2.5">{s.admission_grade}</td>
                    <td className="p-2.5 font-bold">
                      {s.latest_dropout_prob !== null ? `${s.latest_dropout_prob}%` : "-"}
                    </td>
                    <td className="p-2.5">
                      <span
                        className={`px-2 py-0.5 rounded text-[11px] font-bold ${
                          s.latest_risk_level === "High"
                            ? "bg-rose-100 text-rose-800"
                            : s.latest_risk_level === "Moderate"
                            ? "bg-amber-100 text-amber-800"
                            : "bg-emerald-100 text-emerald-800"
                        }`}
                      >
                        {s.latest_risk_level}
                      </span>
                    </td>
                    <td className="p-2.5">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          openStudentDetail(s.id);
                        }}
                        className="text-navy-700 font-semibold hover:underline"
                      >
                        Review
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Selected Student Inspector */}
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-4">
          {selectedStudent ? (
            <>
              <div className="flex items-start justify-between border-b border-slate-100 pb-3">
                <div>
                  <div className="text-xs font-bold text-blue-700">{selectedStudent.student.student_code}</div>
                  <h4 className="font-bold text-navy-950 text-sm">{selectedStudent.student.department}</h4>
                  <div className="text-[11px] text-slate-500">
                    Age: {selectedStudent.student.age_at_enrollment} | Tuition:{" "}
                    {selectedStudent.student.tuition_up_to_date ? "Up to date" : "Overdue"}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => openReport(selectedStudent.student.id)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 bg-slate-100 hover:bg-slate-200 text-navy-900 rounded text-[11px] font-semibold border border-slate-300"
                  >
                    <FileText className="w-3 h-3" /> HTML
                  </button>
                  <button
                    type="button"
                    onClick={() => downloadPdfReport(selectedStudent.student.id)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 bg-navy-900 hover:bg-navy-800 text-white rounded text-[11px] font-semibold"
                  >
                    <FileText className="w-3 h-3" /> PDF
                  </button>
                </div>
              </div>

              <div className="bg-slate-50 p-3 rounded-lg border border-slate-200 text-xs space-y-2.5">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-slate-500 block text-[10px] uppercase">Latest Risk</span>
                    <strong className="text-navy-950">
                      {selectedStudent.student.latest_risk_level} ({selectedStudent.student.latest_dropout_prob ?? "-"}%)
                    </strong>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <select
                      value={assessCheckpoint}
                      onChange={(e) => setAssessCheckpoint(e.target.value)}
                      className="px-1.5 py-1 text-[11px] border border-slate-300 rounded bg-white"
                    >
                      <option value="admission">admission</option>
                      <option value="semester_1">semester_1</option>
                      <option value="semester_2">semester_2</option>
                    </select>
                    <button
                      onClick={() => handleAssessStudent(selectedStudent.student.id)}
                      className="px-2.5 py-1 bg-navy-900 text-white rounded text-[11px] font-semibold hover:bg-navy-800"
                    >
                      Re-Assess
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between pt-2 border-t border-slate-200">
                  <span className="text-[11px] font-semibold text-slate-600">
                    Observed Outcome: <strong>{selectedStudent.student.observed_outcome || "Pending"}</strong>
                  </span>
                  <div className="flex items-center gap-1.5">
                    <select
                      value={outcomeChoice}
                      onChange={(e) => setOutcomeChoice(e.target.value)}
                      className="px-1.5 py-1 text-[11px] border border-slate-300 rounded bg-white"
                    >
                      <option value="Enrolled">Enrolled</option>
                      <option value="Graduate">Graduate</option>
                      <option value="Dropout">Dropout</option>
                    </select>
                    <button
                      type="button"
                      disabled={savingOutcome}
                      onClick={handleRecordOutcome}
                      className="px-2 py-1 bg-blue-700 hover:bg-blue-800 text-white rounded text-[11px] font-semibold"
                    >
                      {savingOutcome ? "Saving..." : "Record"}
                    </button>
                  </div>
                </div>
              </div>

              {selectedStudent.prediction_history?.length > 0 && (
                <div className="space-y-1.5 pt-2 border-t border-slate-100 text-xs">
                  <div className="font-bold text-navy-950">Checkpoint Prediction History & Top Drivers</div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                    {selectedStudent.prediction_history.slice(0, 4).map((ph) => {
                      const drivers = (ph.explanation_json?.factors || ph.explanation_json?.top_drivers || []).slice(0, 3);
                      return (
                        <div key={ph.id} className="p-2 bg-slate-50 border border-slate-200 rounded-lg text-[11px] space-y-1">
                          <div className="flex justify-between font-semibold text-navy-950">
                            <span>{ph.checkpoint} ({ph.model_key})</span>
                            <span>{ph.predicted_class} — {ph.dropout_probability}%</span>
                          </div>
                          {drivers.length > 0 && (
                            <div className="text-[10px] text-slate-600">
                              Top factors:{" "}
                              {drivers
                                .map((d) => `${d.feature} (${d.contribution > 0 ? "+" : ""}${d.contribution}%)`)
                                .join(", ")}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <form onSubmit={handleCreateIntervention} className="space-y-2.5 pt-2 border-t border-slate-100">
                <div className="text-xs font-bold text-navy-950 flex items-center gap-1">
                  <Plus className="w-3.5 h-3.5" /> Add Support Intervention Plan
                </div>
                <select
                  value={newCategory}
                  onChange={(e) => setNewCategory(e.target.value)}
                  className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded-lg bg-white"
                >
                  <option value="academic">Academic Tutoring / Advising</option>
                  <option value="financial">Financial Aid / Bursar Referral</option>
                  <option value="counseling">Student Support / Counseling</option>
                  <option value="multi_domain">Multi-Domain Action Plan</option>
                </select>
                <textarea
                  rows={2}
                  placeholder="Describe supportive non-punitive intervention..."
                  value={newPlanText}
                  onChange={(e) => setNewPlanText(e.target.value)}
                  className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded-lg"
                  required
                />
                <input
                  type="text"
                  placeholder="Optional advisor review notes..."
                  value={newNotes}
                  onChange={(e) => setNewNotes(e.target.value)}
                  className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded-lg"
                />
                <button
                  type="submit"
                  className="w-full py-1.5 bg-emerald-700 hover:bg-emerald-800 text-white text-xs font-semibold rounded-lg"
                >
                  Save Intervention Plan
                </button>
              </form>
            </>
          ) : (
            <div className="text-center py-10 text-xs text-slate-400">
              Select a student record from the roster to inspect checkpoint assessments and manage intervention plans.
            </div>
          )}
        </div>
      </div>

      {/* Interventions Queue */}
      <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm space-y-3">
        <h4 className="font-bold text-navy-950 text-sm flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-600" /> Advisor Intervention Review Queue ({interventions.length})
        </h4>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead className="bg-slate-100 text-slate-700 font-semibold text-[11px]">
              <tr>
                <th className="p-2.5">Student</th>
                <th className="p-2.5">Category</th>
                <th className="p-2.5">Action Plan</th>
                <th className="p-2.5">Advisor Review</th>
                <th className="p-2.5">Progress Status</th>
                <th className="p-2.5">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {interventions.map((iv) => (
                <tr key={iv.id} className="hover:bg-slate-50">
                  <td className="p-2.5 font-bold text-navy-950">{iv.student_code}</td>
                  <td className="p-2.5 capitalize">{iv.category}</td>
                  <td className="p-2.5 max-w-md text-slate-700">{iv.action_plan}</td>
                  <td className="p-2.5">
                    <span className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200 text-[11px] font-semibold">
                      {iv.advisor_review_status}
                    </span>
                  </td>
                  <td className="p-2.5 font-medium">{iv.intervention_status}</td>
                  <td className="p-2.5 flex items-center gap-1.5">
                    {iv.advisor_review_status === "pending_review" && (
                      <>
                        <button
                          onClick={() => handleReviewIntervention(iv.id, "confirmed", "in_progress")}
                          className="px-2 py-1 bg-emerald-600 text-white rounded text-[11px] font-semibold inline-flex items-center gap-1"
                        >
                          <CheckCircle2 className="w-3 h-3" /> Confirm
                        </button>
                        <button
                          onClick={() => handleReviewIntervention(iv.id, "dismissed", "closed")}
                          className="px-2 py-1 bg-slate-200 text-slate-700 rounded text-[11px] font-semibold"
                        >
                          Dismiss
                        </button>
                      </>
                    )}
                    {iv.advisor_review_status === "confirmed" && iv.intervention_status !== "completed" && (
                      <button
                        onClick={() => handleReviewIntervention(iv.id, "confirmed", "completed")}
                        className="px-2 py-1 bg-navy-800 text-white rounded text-[11px] font-semibold"
                      >
                        Mark Completed
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
