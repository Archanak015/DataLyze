import { useState, useEffect } from "react";
import {
  Sparkles,
  BarChart3,
  User,
  Mail,
  Lock,
  Eye,
  EyeOff,
  ArrowRight,
  CheckCircle2,
  AlertCircle,
  Zap,
  ShieldCheck,
  RefreshCw,
  Database,
  X
} from "lucide-react";

const API_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:5000";

function Auth({ onLogin, initialMode = "login", isModal = false, onClose }) {
  const [mode, setMode] = useState(initialMode || "login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  useEffect(() => {
    if (initialMode) {
      setMode(initialMode);
    }
  }, [initialMode]);
  const [showPassword, setShowPassword] = useState(false);

  const [loading, setLoading] = useState(false);
  const [demoLoading, setDemoLoading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    setLoading(true);

    try {
      const endpoint = mode === "login" ? "/api/auth/login" : "/api/auth/register";
      const body = mode === "login" ? { email, password } : { name, email, password };

      const response = await fetch(`${API_URL}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      const result = await response.json();

      if (!response.ok || !result.success) {
        throw new Error(result.message || result.error || "Authentication failed.");
      }

      if (mode === "register") {
        setSuccess("Registration successful! Logging you in...");
        // Auto-login with the generated token if available
        if (result.token && result.user) {
          localStorage.setItem("datalyze_token", result.token);
          localStorage.setItem("datalyze_user", JSON.stringify(result.user));
          setTimeout(() => {
            onLogin(result.user);
          }, 600);
        } else {
          setMode("login");
          setPassword("");
        }
      } else {
        localStorage.setItem("datalyze_token", result.token);
        localStorage.setItem("datalyze_user", JSON.stringify(result.user));
        onLogin(result.user);
      }
    } catch (err) {
      console.error(err);
      setError(err.message || "Unable to connect to server. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  const handleDemoLogin = async () => {
    setError("");
    setSuccess("");
    setDemoLoading(true);

    try {
      const response = await fetch(`${API_URL}/api/auth/demo`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });

      const result = await response.json();

      if (!response.ok || !result.success) {
        throw new Error(result.message || "Failed to initiate demo session.");
      }

      setSuccess("Logged in as Demo Analyst! Redirecting...");
      localStorage.setItem("datalyze_token", result.token);
      localStorage.setItem("datalyze_user", JSON.stringify(result.user));

      setTimeout(() => {
        onLogin(result.user);
      }, 500);
    } catch (err) {
      console.error(err);
      setError(err.message || "Demo login failed.");
    } finally {
      setDemoLoading(false);
    }
  };

  return (
    <div
      className={`auth-root ${isModal ? "auth-modal-overlay" : ""}`}
      onClick={(e) => {
        if (isModal && onClose && e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        .auth-root {
          min-height: 100vh;
          width: 100%;
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 24px;
          background: #0f172a;
          background-image:
            radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.25) 0px, transparent 50%),
            radial-gradient(at 100% 0%, rgba(168, 85, 247, 0.2) 0px, transparent 50%),
            radial-gradient(at 50% 100%, rgba(30, 27, 75, 0.8) 0px, transparent 60%);
          font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
          position: relative;
          overflow: hidden;
          box-sizing: border-box;
        }

        .auth-modal-overlay {
          position: fixed !important;
          inset: 0 !important;
          z-index: 9999 !important;
          background: rgba(5, 9, 18, 0.82) !important;
          backdrop-filter: blur(14px) !important;
          -webkit-backdrop-filter: blur(14px) !important;
        }

        .auth-modal-close-btn {
          position: absolute;
          top: 14px;
          right: 14px;
          width: 32px;
          height: 32px;
          border-radius: 50%;
          border: 1px solid #e2e8f0;
          background: #f8fafc;
          color: #64748b;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          z-index: 20;
          transition: all 0.2s ease;
        }

        .auth-modal-close-btn:hover {
          background: #e2e8f0;
          color: #0f172a;
          transform: scale(1.05);
        }

        .auth-root * {
          box-sizing: border-box;
        }

        /* Ambient glow spots */
        .ambient-blur-1 {
          position: absolute;
          width: 500px;
          height: 500px;
          border-radius: 50%;
          background: radial-gradient(circle, rgba(99, 102, 241, 0.15) 0%, rgba(79, 70, 229, 0) 70%);
          top: -150px;
          left: -100px;
          pointer-events: none;
        }

        .ambient-blur-2 {
          position: absolute;
          width: 450px;
          height: 450px;
          border-radius: 50%;
          background: radial-gradient(circle, rgba(236, 72, 153, 0.12) 0%, rgba(219, 39, 119, 0) 70%);
          bottom: -100px;
          right: -100px;
          pointer-events: none;
        }

        .auth-card {
          width: 100%;
          max-width: 460px;
          background: #ffffff;
          border-radius: 24px;
          box-shadow:
            0 25px 60px -15px rgba(0, 0, 0, 0.4),
            0 0 0 1px rgba(255, 255, 255, 0.1);
          position: relative;
          overflow: hidden;
          z-index: 10;
          animation: cardFadeIn 0.4s ease-out;
        }

        @keyframes cardFadeIn {
          from {
            opacity: 0;
            transform: translateY(16px) scale(0.98);
          }
          to {
            opacity: 1;
            transform: translateY(0) scale(1);
          }
        }

        .auth-card-top-bar {
          height: 5px;
          width: 100%;
          background: linear-gradient(90deg, #4f46e5, #9333ea, #06b6d4, #4f46e5);
          background-size: 300% 100%;
          animation: gradientShift 6s ease infinite;
        }

        @keyframes gradientShift {
          0% { background-position: 0% 50%; }
          50% { background-position: 100% 50%; }
          100% { background-position: 0% 50%; }
        }

        .auth-card-body {
          padding: 36px 36px 32px 36px;
        }

        /* Brand Header */
        .brand-container {
          display: flex;
          align-items: center;
          gap: 14px;
          margin-bottom: 24px;
        }

        .brand-logo-icon {
          width: 48px;
          height: 48px;
          border-radius: 14px;
          background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
          display: flex;
          align-items: center;
          justify-content: center;
          color: white;
          box-shadow: 0 8px 16px -3px rgba(79, 70, 229, 0.4);
        }

        .brand-name {
          font-size: 22px;
          font-weight: 800;
          color: #0f172a;
          letter-spacing: -0.5px;
          line-height: 1.2;
        }

        .brand-badge {
          display: inline-flex;
          align-items: center;
          gap: 4px;
          background: #eef2ff;
          color: #4338ca;
          font-size: 11px;
          font-weight: 700;
          padding: 2px 8px;
          border-radius: 12px;
          margin-top: 3px;
          letter-spacing: 0.3px;
        }

        /* Mode Selector Tabs */
        .tab-switcher {
          display: flex;
          background: #f1f5f9;
          border-radius: 12px;
          padding: 4px;
          margin-bottom: 24px;
          gap: 4px;
        }

        .tab-button {
          flex: 1;
          padding: 9px 14px;
          font-size: 13.5px;
          font-weight: 600;
          border: none;
          background: transparent;
          color: #64748b;
          border-radius: 9px;
          cursor: pointer;
          transition: all 0.2s ease;
        }

        .tab-button.active {
          background: #ffffff;
          color: #1e1b4b;
          box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
          font-weight: 700;
        }

        .form-heading {
          font-size: 20px;
          font-weight: 700;
          color: #0f172a;
          margin-bottom: 6px;
        }

        .form-subtitle {
          font-size: 13.5px;
          color: #64748b;
          margin-bottom: 22px;
          line-height: 1.4;
        }

        /* Alert Banners */
        .alert-container {
          display: flex;
          align-items: flex-start;
          gap: 10px;
          padding: 12px 14px;
          border-radius: 12px;
          font-size: 13.5px;
          margin-bottom: 20px;
          line-height: 1.4;
          animation: alertSlide 0.2s ease-out;
        }

        @keyframes alertSlide {
          from { opacity: 0; transform: translateY(-6px); }
          to { opacity: 1; transform: translateY(0); }
        }

        .alert-error {
          background: #fef2f2;
          color: #991b1b;
          border: 1px solid #fecaca;
        }

        .alert-success {
          background: #f0fdf4;
          color: #166534;
          border: 1px solid #bbf7d0;
        }

        /* Form Fields */
        .field-group {
          margin-bottom: 18px;
        }

        .field-label {
          display: block;
          font-size: 13px;
          font-weight: 600;
          color: #334155;
          margin-bottom: 7px;
        }

        .input-wrapper {
          position: relative;
          display: flex;
          align-items: center;
          width: 100%;
        }

        .input-icon {
          position: absolute;
          left: 14px;
          color: #94a3b8;
          pointer-events: none;
          display: flex;
          align-items: center;
          justify-content: center;
        }

        .auth-input {
          width: 100% !important;
          height: 46px;
          padding: 0 42px 0 42px !important;
          background: #f8fafc;
          border: 1.5px solid #e2e8f0;
          border-radius: 12px;
          font-size: 14px;
          color: #0f172a;
          outline: none;
          transition: all 0.2s ease;
          font-family: inherit;
        }

        .auth-input::placeholder {
          color: #94a3b8;
        }

        .auth-input:focus {
          background: #ffffff;
          border-color: #6366f1;
          box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.12);
        }

        .toggle-password-btn {
          position: absolute;
          right: 12px;
          background: none;
          border: none;
          color: #94a3b8;
          cursor: pointer;
          padding: 6px;
          display: flex;
          align-items: center;
          justify-content: center;
          border-radius: 6px;
          transition: color 0.2s;
        }

        .toggle-password-btn:hover {
          color: #475569;
        }

        /* Buttons */
        .submit-btn {
          width: 100%;
          height: 48px;
          background: linear-gradient(135deg, #4f46e5 0%, #6366f1 50%, #7c3aed 100%);
          color: #ffffff;
          border: none;
          border-radius: 12px;
          font-size: 15px;
          font-weight: 700;
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 8px;
          box-shadow: 0 10px 20px -5px rgba(79, 70, 229, 0.45);
          transition: all 0.2s ease;
          margin-top: 6px;
        }

        .submit-btn:hover:not(:disabled) {
          transform: translateY(-1.5px);
          box-shadow: 0 14px 24px -5px rgba(79, 70, 229, 0.55);
        }

        .submit-btn:active:not(:disabled) {
          transform: translateY(0);
        }

        .submit-btn:disabled {
          opacity: 0.7;
          cursor: not-allowed;
        }

        /* Divider */
        .auth-divider {
          display: flex;
          align-items: center;
          margin: 22px 0 16px 0;
          color: #94a3b8;
          font-size: 11.5px;
          font-weight: 700;
          letter-spacing: 0.8px;
          text-transform: uppercase;
        }

        .auth-divider::before,
        .auth-divider::after {
          content: "";
          flex: 1;
          height: 1px;
          background: #e2e8f0;
        }

        .auth-divider span {
          padding: 0 12px;
        }

        /* 1-Click Demo Button */
        .demo-btn {
          width: 100%;
          height: 44px;
          background: #f8fafc;
          color: #334155;
          border: 1.5px dashed #cbd5e1;
          border-radius: 12px;
          font-size: 13.5px;
          font-weight: 700;
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 8px;
          transition: all 0.2s ease;
        }

        .demo-btn:hover:not(:disabled) {
          background: #eef2ff;
          border-color: #818cf8;
          color: #4338ca;
        }

        .demo-btn:disabled {
          opacity: 0.6;
          cursor: not-allowed;
        }

        /* Trust footer */
        .trust-footer {
          margin-top: 24px;
          padding-top: 18px;
          border-top: 1px solid #f1f5f9;
          display: flex;
          align-items: center;
          justify-content: space-around;
          font-size: 11.5px;
          color: #64748b;
          font-weight: 600;
        }

        .trust-item {
          display: flex;
          align-items: center;
          gap: 5px;
        }

        .spin-icon {
          animation: spin 1s linear infinite;
        }

        @keyframes spin {
          from { transform: rotate(0deg); }
          to { transform: rotate(360deg); }
        }
      `}</style>

      {/* Ambient background glow elements */}
      <div className="ambient-blur-1" />
      <div className="ambient-blur-2" />

      <div className="auth-card">
        {isModal && onClose && (
          <button
            type="button"
            className="auth-modal-close-btn"
            onClick={onClose}
            aria-label="Close modal"
          >
            <X size={17} />
          </button>
        )}
        <div className="auth-card-top-bar" />

        <div className="auth-card-body">
          {/* Brand Header */}
          <div className="brand-container">
            <div className="brand-logo-icon">
              <BarChart3 size={26} strokeWidth={2.4} />
            </div>
            <div>
              <div className="brand-name">DataLyze</div>
              <div className="brand-badge">
                <Sparkles size={12} />
                Agentic AI Data Analytics
              </div>
            </div>
          </div>

          {/* Tab Switcher */}
          <div className="tab-switcher">
            <button
              type="button"
              className={`tab-button ${mode === "login" ? "active" : ""}`}
              onClick={() => {
                setMode("login");
                setError("");
                setSuccess("");
              }}
            >
              Sign In
            </button>
            <button
              type="button"
              className={`tab-button ${mode === "register" ? "active" : ""}`}
              onClick={() => {
                setMode("register");
                setError("");
                setSuccess("");
              }}
            >
              Create Account
            </button>
          </div>

          <div className="form-heading">
            {mode === "login" ? "Welcome back" : "Get started with DataLyze"}
          </div>
          <div className="form-subtitle">
            {mode === "login"
              ? "Access your multi-source AI dashboards and analytics copilot."
              : "Register to analyze CSV, Excel, SQL, MongoDB, and AI prompts."}
          </div>

          {/* Feedback Alerts */}
          {error && (
            <div className="alert-container alert-error">
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
              <div>{error}</div>
            </div>
          )}

          {success && (
            <div className="alert-container alert-success">
              <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 1 }} />
              <div>{success}</div>
            </div>
          )}

          {/* Auth Form */}
          <form onSubmit={handleSubmit}>
            {mode === "register" && (
              <div className="field-group">
                <label className="field-label">Full Name</label>
                <div className="input-wrapper">
                  <div className="input-icon">
                    <User size={18} />
                  </div>
                  <input
                    type="text"
                    className="auth-input"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="e.g. Alex Rivera"
                    required
                  />
                </div>
              </div>
            )}

            <div className="field-group">
              <label className="field-label">Email Address</label>
              <div className="input-wrapper">
                <div className="input-icon">
                  <Mail size={18} />
                </div>
                <input
                  type="email"
                  className="auth-input"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="name@company.com"
                  required
                />
              </div>
            </div>

            <div className="field-group">
              <label className="field-label">Password</label>
              <div className="input-wrapper">
                <div className="input-icon">
                  <Lock size={18} />
                </div>
                <input
                  type={showPassword ? "text" : "password"}
                  className="auth-input"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={mode === "register" ? "At least 6 characters" : "Enter password"}
                  minLength={6}
                  required
                />
                <button
                  type="button"
                  className="toggle-password-btn"
                  onClick={() => setShowPassword(!showPassword)}
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
            </div>

            <button type="submit" disabled={loading || demoLoading} className="submit-btn">
              {loading ? (
                <>
                  <RefreshCw size={18} className="spin-icon" />
                  <span>Processing...</span>
                </>
              ) : (
                <>
                  <span>{mode === "login" ? "Sign In to Dashboard" : "Create Account"}</span>
                  <ArrowRight size={18} />
                </>
              )}
            </button>
          </form>

          {/* Quick Demo Login Option */}
          <div className="auth-divider">
            <span>Or Quick Demo</span>
          </div>

          <button
            type="button"
            className="demo-btn"
            onClick={handleDemoLogin}
            disabled={loading || demoLoading}
          >
            {demoLoading ? (
              <>
                <RefreshCw size={16} className="spin-icon" />
                <span>Launching Demo Session...</span>
              </>
            ) : (
              <>
                <Zap size={16} style={{ color: "#eab308" }} />
                <span>1-Click Demo Analyst Login</span>
              </>
            )}
          </button>

          {/* Trust Badges */}
          <div className="trust-footer">
            <div className="trust-item">
              <ShieldCheck size={14} style={{ color: "#10b981" }} />
              <span>JWT Encrypted</span>
            </div>
            <div className="trust-item">
              <Database size={14} style={{ color: "#6366f1" }} />
              <span>Multi-Source</span>
            </div>
            <div className="trust-item">
              <Sparkles size={14} style={{ color: "#a855f7" }} />
              <span>AI-Powered</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default Auth;