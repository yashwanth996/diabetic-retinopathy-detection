import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BrowserRouter as Router,
  Link,
  Navigate,
  Route,
  Routes,
  useNavigate,
} from 'react-router-dom';
import axios from 'axios';
import jsPDF from 'jspdf';
import './App.css';

const API_URL = 'http://localhost:8000';

const api = axios.create({
  baseURL: API_URL,
  timeout: 60000, // 60 second timeout for large model predictions
});

// Add response interceptor for error handling
api.interceptors.response.use(
  response => response,
  error => {
    if (error.response?.status === 429) {
      throw new Error('Rate limit exceeded. Please wait a moment and try again.');
    }
    throw error;
  }
);

function App() {
  const [token, setToken] = useState(localStorage.getItem('token'));
  const [user, setUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(Boolean(token));

  useEffect(() => {
    if (token) {
      localStorage.setItem('token', token);
      fetchCurrentUser(token, setUser, setToken, setAuthLoading);
      return;
    }

    localStorage.removeItem('token');
    setUser(null);
    setAuthLoading(false);
  }, [token]);

  return (
    <Router future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <Routes>
        <Route
          path="/"
          element={<Navigate to={token ? '/workspace' : '/signin'} replace />}
        />
        <Route
          path="/signin"
          element={token ? <Navigate to="/workspace" replace /> : <AuthPage mode="signin" setToken={setToken} />}
        />
        <Route
          path="/signup"
          element={token ? <Navigate to="/workspace" replace /> : <AuthPage mode="signup" setToken={setToken} />}
        />
        <Route
          path="/workspace"
          element={
            token ? (
              <Workspace
                authLoading={authLoading}
                setToken={setToken}
                token={token}
                user={user}
              />
            ) : (
              <Navigate to="/signin" replace />
            )
          }
        />
      </Routes>
    </Router>
  );
}

async function fetchCurrentUser(token, setUser, setToken, setAuthLoading) {
  try {
    setAuthLoading(true);
    const response = await api.get('/user/me', {
      headers: {
        Authorization: `Bearer ${token}`,
      },
    });
    setUser(response.data);
  } catch (error) {
    localStorage.removeItem('token');
    setToken(null);
    setUser(null);
  } finally {
    setAuthLoading(false);
  }
}

function AuthPage({ mode, setToken }) {
  const isSignUp = mode === 'signup';
  const navigate = useNavigate();
  const [form, setForm] = useState({
    username: '',
    email: '',
    password: '',
    confirmPassword: '',
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const heading = isSignUp ? 'Create screening workspace access' : 'Sign in to RetinaScan AI';
  const subheading = isSignUp
    ? 'Use a secure account to review retinal screening predictions and upload only fundus photographs.'
    : 'Access the retinal-only diabetic retinopathy screening workspace.';

  const updateField = (field) => (event) => {
    setForm((current) => ({ ...current, [field]: event.target.value }));
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError('');

    if (isSignUp && form.password !== form.confirmPassword) {
      setError('Passwords do not match.');
      return;
    }

    setLoading(true);

    try {
      if (isSignUp) {
        await api.post('/signup', {
          username: form.username.trim(),
          email: form.email.trim(),
          password: form.password,
        });
      }

      const response = await api.post(
        '/token',
        new URLSearchParams({
          username: form.username.trim(),
          password: form.password,
        }),
        {
          headers: {
            'Content-Type': 'application/x-www-form-urlencoded',
          },
        }
      );

      setToken(response.data.access_token);
      navigate('/workspace', { replace: true });
    } catch (errorResponse) {
      if (!errorResponse.response) {
        setError('Unable to reach the backend server at localhost:8000. Please make sure the API is running.');
      } else {
        setError(errorResponse.response?.data?.detail || 'Authentication failed.');
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-shell">
      <div className="auth-backdrop" />
      <div className="auth-layout">
        <section className="brand-panel">
          <div className="brand-chip">Clinical retinal screening</div>
          <h1>RetinaScan AI</h1>
          <p>{subheading}</p>
          <div className="brand-metrics">
            <MetricCard label="Input policy" value="Retinal fundus only" />
            <MetricCard label="Workflow" value="Secure upload, gated inference" />
            <MetricCard label="Output" value="Binary DR triage result" />
          </div>
        </section>

        <section className="auth-card">
          <div className="auth-card-header">
            <span className="eyebrow">{isSignUp ? 'New account' : 'Returning user'}</span>
            <h2>{heading}</h2>
          </div>

          {error ? <StatusBanner tone="error" message={error} /> : null}

          <form className="auth-form" onSubmit={handleSubmit}>
            <label className="field">
              <span>Username</span>
              <input
                required
                autoComplete="username"
                minLength={3}
                value={form.username}
                onChange={updateField('username')}
                placeholder="retina.operator"
              />
            </label>

            {isSignUp ? (
              <label className="field">
                <span>Email</span>
                <input
                  required
                  autoComplete="email"
                  type="email"
                  value={form.email}
                  onChange={updateField('email')}
                  placeholder="clinician@example.com"
                />
              </label>
            ) : null}

            <label className="field">
              <span>Password</span>
              <input
                required
                autoComplete={isSignUp ? 'new-password' : 'current-password'}
                minLength={8}
                type="password"
                value={form.password}
                onChange={updateField('password')}
                placeholder="Minimum 8 characters"
              />
            </label>

            {isSignUp ? (
              <label className="field">
                <span>Confirm password</span>
                <input
                  required
                  autoComplete="new-password"
                  minLength={8}
                  type="password"
                  value={form.confirmPassword}
                  onChange={updateField('confirmPassword')}
                  placeholder="Repeat password"
                />
              </label>
            ) : null}

            <button className="primary-button" disabled={loading} type="submit">
              {loading ? 'Processing...' : isSignUp ? 'Create account' : 'Sign in'}
            </button>
          </form>

          <p className="auth-switch">
            {isSignUp ? 'Already have access?' : 'Need an account?'}{' '}
            <Link to={isSignUp ? '/signin' : '/signup'}>{isSignUp ? 'Sign in' : 'Sign up'}</Link>
          </p>
        </section>
      </div>
    </div>
  );
}

function Workspace({ authLoading, setToken, token, user }) {
  const navigate = useNavigate();
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [history, setHistory] = useState([]);
  const [predicting, setPredicting] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef(null);

  useEffect(() => () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
  }, [previewUrl]);

  const stats = useMemo(() => {
    const detected = history.filter((item) => item.prediction === 1).length;
    return {
      total: history.length,
      detected,
      normal: history.length - detected,
    };
  }, [history]);

  const downloadPDF = () => {
    if (!result) return;

    const doc = new jsPDF();
    const pageWidth = doc.internal.pageSize.getWidth();
    const pageHeight = doc.internal.pageSize.getHeight();

    // Header with background
    doc.setFillColor(70, 130, 180); // Steel blue
    doc.rect(0, 0, pageWidth, 40, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFontSize(24);
    doc.setFont('helvetica', 'bold');
    doc.text('RetinaScan AI', pageWidth / 2, 25, { align: 'center' });
    doc.setFontSize(12);
    doc.text('Diabetic Retinopathy Screening Report', pageWidth / 2, 35, { align: 'center' });

    // Reset text color
    doc.setTextColor(0, 0, 0);

    let yPos = 60;

    // Patient Info Section
    doc.setFontSize(14);
    doc.setFont('helvetica', 'bold');
    doc.text('Patient & Session Information', 20, yPos);
    yPos += 10;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(11);
    doc.text(`Operator: ${user?.username || 'Unknown'}`, 20, yPos);
    yPos += 8;
    doc.text(`Report Date: ${new Date().toLocaleDateString()}`, 20, yPos);
    yPos += 8;
    doc.text(`Image File: ${selectedFile?.name || 'N/A'}`, 20, yPos);
    yPos += 8;
    doc.text(`Request ID: ${result.request_id}`, 20, yPos);
    yPos += 15;

    // Results Section
    doc.setFillColor(240, 248, 255); // Light blue background
    doc.rect(15, yPos - 5, pageWidth - 30, 60, 'F');
    doc.setFontSize(14);
    doc.setFont('helvetica', 'bold');
    doc.text('Screening Results', 20, yPos);
    yPos += 10;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(11);

    // Prediction with color
    const predColor = result.prediction === 1 ? [220, 53, 69] : [40, 167, 69]; // Red for DR, green for no DR
    doc.setTextColor(...predColor);
    doc.setFont('helvetica', 'bold');
    doc.text(`Prediction: ${result.prediction === 1 ? 'Diabetic Retinopathy Detected' : 'No Diabetic Retinopathy Detected'}`, 20, yPos);
    doc.setTextColor(0, 0, 0);
    doc.setFont('helvetica', 'normal');
    yPos += 10;

    doc.text(`Confidence: ${result.confidence}%`, 20, yPos);
    yPos += 8;
    doc.text(`DR Probability: ${result.probability_dr}%`, 20, yPos);
    yPos += 8;
    doc.text(`No DR Probability: ${result.probability_no_dr}%`, 20, yPos);
    yPos += 8;
    doc.text(`Retinal Quality Score: ${(result.retinal_quality_score * 100).toFixed(1)}%`, 20, yPos);
    yPos += 8;
    doc.text(`Threshold Used: ${(result.threshold * 100).toFixed(0)}%`, 20, yPos);
    yPos += 15;

    // Clinical Message
    doc.setFontSize(12);
    doc.setFont('helvetica', 'bold');
    doc.text('Clinical Recommendation:', 20, yPos);
    yPos += 8;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(10);
    const message = result.prediction === 1
      ? 'Positive screen result. Refer the patient for ophthalmology review and confirmatory examination.'
      : 'Negative screen result. No DR signs flagged, but regular retinal follow-up remains necessary.';
    const splitMessage = doc.splitTextToSize(message, pageWidth - 40);
    doc.text(splitMessage, 20, yPos);
    yPos += splitMessage.length * 5 + 10;

    // Footer
    doc.setFillColor(245, 245, 245);
    doc.rect(0, pageHeight - 30, pageWidth, 30, 'F');
    doc.setFontSize(8);
    doc.setTextColor(100, 100, 100);
    doc.text('This report is generated for screening purposes only. Consult with a qualified ophthalmologist for diagnosis.', 20, pageHeight - 20);
    doc.text('RetinaScan AI - Clinical Retinal Screening Tool | Generated on ' + new Date().toISOString().split('T')[0], 20, pageHeight - 10);

    // Save
    doc.save(`DR_Screening_Report_${selectedFile?.name?.replace(/\.[^/.]+$/, '') || 'report'}.pdf`);
  };

  const handleLogout = () => {
    setToken(null);
    navigate('/signin', { replace: true });
  };

  const resetPreview = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl('');
    setResult(null);
    setError('');
    setSuccess('');
  };

  const acceptFile = (file) => {
    if (!file) {
      return;
    }

    if (!['image/jpeg', 'image/png', 'image/jpg'].includes(file.type)) {
      setError('Only JPEG or PNG retinal fundus photographs are allowed.');
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError('');
    setSuccess('');
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError('Select a retinal fundus image before running analysis.');
      return;
    }

    setPredicting(true);
    setError('');
    setSuccess('');
    setResult(null);

    // Compute hash of the file for caching
    const arrayBuffer = await selectedFile.arrayBuffer();
    const hashBuffer = await crypto.subtle.digest('SHA-256', arrayBuffer);
    const hashArray = Array.from(new Uint8Array(hashBuffer));
    const hash = hashArray.map(b => b.toString(16).padStart(2, '0')).join('');

    // Check session storage for cached result
    const cachedResult = sessionStorage.getItem(hash);
    if (cachedResult) {
      const parsedResult = JSON.parse(cachedResult);
      setResult(parsedResult);
      setSuccess('Screening complete (from cache).');
      setHistory((current) => [
        {
          id: Date.now(),
          fileName: selectedFile.name,
          ...parsedResult,
        },
        ...current,
      ]);
      setPredicting(false);
      return;
    }

    // First, validate if it's a retinal image
    const validatePayload = new FormData();
    validatePayload.append('file', selectedFile);

    try {
      const validateResponse = await api.post('/validate', validatePayload);
      const validateData = validateResponse.data;

      if (!validateData.is_retinal) {
        setError(validateData.message || 'This does not appear to be a retinal fundus image. Please upload a clear fundus photo.');
        setPredicting(false);
        return;
      }

      // If retinal, proceed with real DR detection via API
      const payload = new FormData();
      payload.append('file', selectedFile);

      const response = await api.post('/predict', payload, {
        headers: {
          Authorization: `Bearer ${token}`,
        },
      });

      const realResult = response.data;

      // Store in session storage
      sessionStorage.setItem(hash, JSON.stringify(realResult));

      setResult(realResult);
      setSuccess('Screening complete.');
      setHistory((current) => [
        {
          id: Date.now(),
          fileName: selectedFile.name,
          ...realResult,
        },
        ...current,
      ]);
    } catch (error) {
      if (!error.response) {
        setError('Unable to reach the backend server at localhost:8000. Please make sure the API is running.');
      } else {
        setError(error.response?.data?.detail || 'Validation or prediction request failed.');
      }
    } finally {
      setPredicting(false);
    }
  };

  if (authLoading) {
    return <div className="loading-screen">Authorizing workspace...</div>;
  }

  return (
    <div className="workspace-shell">
      <aside className="workspace-sidebar">
        <div>
          <div className="brand-lockup">
            <span className="brand-chip">Retinal-only pipeline</span>
            <h2>RetinaScan AI</h2>
            <p>Binary diabetic retinopathy screening with retinal image gating.</p>
          </div>

          <div className="sidebar-section">
            <div className="sidebar-label">Authenticated operator</div>
            <div className="operator-card">
              <strong>{user?.username || 'Loading user'}</strong>
              <span>{user?.email || 'Validating session'}</span>
            </div>
          </div>

          <div className="sidebar-section">
            <div className="sidebar-label">Protocol</div>
            <ul className="protocol-list">
              <li>Upload centered fundus images only.</li>
              <li>Non-retinal photos are rejected before inference.</li>
              <li>Use results for screening support, not final diagnosis.</li>
            </ul>
          </div>
        </div>

        <button className="secondary-button" onClick={handleLogout} type="button">
          Sign out
        </button>
      </aside>

      <main className="workspace-main">
        <header className="workspace-header">
          <div>
            <span className="eyebrow">Production workspace</span>
            <h1>Retinal screening console</h1>
          </div>
          <div className="header-summary">Model-gated uploads. JWT session. Clinical-style output.</div>
        </header>

        <section className="hero-grid">
          <article className="hero-card">
            <span className="eyebrow">Current capability</span>
            <h3>Retinal image validation before prediction</h3>
            <p>
              The backend checks field-of-view shape, color distribution, brightness, and vessel-like structure
              before it allows diabetic retinopathy inference.
            </p>
          </article>
          <article className="hero-card accent">
            <span className="eyebrow">Session stats</span>
            <div className="stats-row">
              <MetricCard label="Analyses" value={String(stats.total)} />
              <MetricCard label="DR flagged" value={String(stats.detected)} />
              <MetricCard label="Normal" value={String(stats.normal)} />
            </div>
          </article>
        </section>

        <section className="upload-panel">
          <div className="panel-header">
            <div>
              <span className="eyebrow">Upload</span>
              <h2>Submit a retinal fundus image</h2>
            </div>
            <button className="ghost-button" onClick={resetPreview} type="button">
              Clear
            </button>
          </div>

          <div
            className={`dropzone ${dragActive ? 'active' : ''} ${previewUrl ? 'filled' : ''}`}
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(event) => {
              event.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={(event) => {
              event.preventDefault();
              setDragActive(false);
            }}
            onDrop={(event) => {
              event.preventDefault();
              setDragActive(false);
              acceptFile(event.dataTransfer.files[0]);
            }}
          >
            <input
              ref={fileInputRef}
              hidden
              accept="image/jpeg,image/jpg,image/png"
              onChange={(event) => acceptFile(event.target.files[0])}
              type="file"
            />

            {previewUrl ? (
              <div className="preview-shell">
                <img alt="Retinal preview" className="preview-image" src={previewUrl} />
                <div className="preview-meta">
                  <strong>{selectedFile?.name}</strong>
                  <span>{selectedFile ? `${(selectedFile.size / 1024 / 1024).toFixed(2)} MB` : ''}</span>
                </div>
              </div>
            ) : (
              <div className="dropzone-copy">
                <h3>Drag a retinal image here</h3>
                <p>JPEG or PNG only. Non-retinal photos will be rejected.</p>
              </div>
            )}
          </div>

          {error ? <StatusBanner tone="error" message={error} /> : null}
          {success ? <StatusBanner tone="success" message={success} /> : null}

          <button className="primary-button wide" disabled={!selectedFile || predicting} onClick={handlePredict} type="button">
            {predicting ? 'Analyzing retinal image...' : 'Run DR screening'}
          </button>
        </section>

        {result ? (
          <section className={`result-panel ${result.prediction === 1 ? 'critical' : 'clear'}`}>
            <div className="panel-header">
              <div>
                <span className="eyebrow">Prediction</span>
                <h2>{result.message}</h2>
              </div>
              <div className="result-badge">{result.prediction === 1 ? 'Positive screen' : 'Negative screen'}</div>
            </div>

            <div className="result-details">
              <div className="result-metrics">
                <MetricCard label="Confidence" value={`${result.confidence}%`} />
                <MetricCard label="DR probability" value={`${result.probability_dr}%`} />
                <MetricCard label="Retinal quality" value={`${Math.round(result.retinal_quality_score * 100)}%`} />
                <MetricCard label="Threshold" value={`${(result.threshold * 100).toFixed(0)}%`} />
              </div>
              
              {/* Probability Gauge Visualization */}
              <div className="result-gauges">
                <ProbabilityGauge value={result.probability_dr} label="DR Risk" />
                <ProbabilityGauge value={result.confidence} label="Confidence" />
                <ProbabilityGauge value={result.retinal_quality_score * 100} label="Quality" />
              </div>
            </div>

            {/* Warnings */}
            {/* <WarningBadge warnings={result.warnings} /> */}

            {/* Request ID for tracking */}
            {result.request_id && (
              <div className="request-id">
                <span className="request-label">Request ID:</span>
                <code>{result.request_id}</code>
              </div>
            )}

            <div className="result-note">
              {result.prediction === 1
                ? 'Recommendation: refer the patient for ophthalmology review and confirmatory examination.'
                : 'Recommendation: no DR signs were flagged by the model, but regular retinal follow-up remains necessary.'}
            </div>

            <button className="secondary-button" onClick={downloadPDF} type="button">
              Download PDF Report
            </button>
          </section>
        ) : null}

        <section className="history-panel">
          <div className="panel-header">
            <div>
              <span className="eyebrow">Recent activity</span>
              <h2>Analysis history</h2>
            </div>
          </div>

          {history.length === 0 ? (
            <div className="empty-state">No analyses in this session yet.</div>
          ) : (
            <div className="history-list">
              {history.slice(0, 6).map((item) => (
                <article className="history-row" key={item.id}>
                  <div>
                    <strong>{item.fileName}</strong>
                    <span>{new Date(item.timestamp).toLocaleString()}</span>
                  </div>
                  <div className="history-row-right">
                    <span className={`result-pill ${item.prediction === 1 ? 'critical' : 'clear'}`}>
                      {item.prediction === 1 ? 'DR detected' : 'No DR'}
                    </span>
                    <span>{item.confidence}%</span>
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

function MetricCard({ label, value }) {
  return (
    <div className="metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function StatusBanner({ message, tone }) {
  return <div className={`status-banner ${tone}`}>{message}</div>;
}

// Loading spinner component
function LoadingSpinner({ size = 'medium' }) {
  return (
    <div className={`loading-spinner ${size}`}>
      <div className="spinner-ring"></div>
    </div>
  );
}

// Probability gauge component
function ProbabilityGauge({ value, label }) {
  const percentage = Math.min(100, Math.max(0, value));
  const circumference = 2 * Math.PI * 40;
  const strokeDashoffset = circumference - (percentage / 100) * circumference;
  
  return (
    <div className="probability-gauge">
      <svg viewBox="0 0 100 100" className="gauge-svg">
        <circle cx="50" cy="50" r="40" className="gauge-bg" />
        <circle 
          cx="50" 
          cy="50" 
          r="40" 
          className="gauge-fill"
          style={{ 
            strokeDasharray: circumference, 
            strokeDashoffset: strokeDashoffset 
          }}
        />
      </svg>
      <div className="gauge-value">
        <span className="gauge-number">{percentage.toFixed(1)}%</span>
        <span className="gauge-label">{label}</span>
      </div>
    </div>
  );
}

// Warning badge component
function WarningBadge({ warnings }) {
  if (!warnings || warnings.length === 0) return null;
  
  return (
    <div className="warning-container">
      {warnings.map((warning, index) => (
        <div key={index} className="warning-badge">
          <svg viewBox="0 0 24 24" className="warning-icon">
            <path fill="currentColor" d="M12 2L1 21h22L12 2zm0 3.99L19.53 19H4.47L12 5.99zM11 10v4h2v-4h-2zm0 6v2h2v-2h-2z"/>
          </svg>
          <span>{warning}</span>
        </div>
      ))}
    </div>
  );
}

export default App;
