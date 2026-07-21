import { useState, useEffect } from 'react';
import axios from 'axios';
import { UploadCloud, Search, Database, Cpu, Activity, RefreshCw, Loader2, FileText, CheckCircle2 } from 'lucide-react';
import './index.css';

const API_URL = 'http://localhost:8000';

function App() {
  const [stats, setStats] = useState({ status: 'OFFLINE', indexed_chunks: 0, topic: 'None' });
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [query, setQuery] = useState('');
  const [loadingQuery, setLoadingQuery] = useState(false);
  const [result, setResult] = useState(null);
  const [useLLM, setUseLLM] = useState(true);

  const fetchStats = async () => {
    try {
      const res = await axios.get(`${API_URL}/stats`);
      setStats(res.data);
    } catch (err) {
      console.error("Failed to fetch stats", err);
    }
  };

  useEffect(() => {
    fetchStats();
  }, []);

  const handleUpload = async () => {
    if (!file) return;
    setUploading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      await axios.post(`${API_URL}/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      fetchStats();
      // Optional: auto-clear the file after success
    } catch (err) {
      alert("Upload failed. Make sure backend is running.");
    } finally {
      setUploading(false);
      setFile(null);
    }
  };

  const handleQuery = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoadingQuery(true);
    setResult(null);

    try {
      const res = await axios.post(`${API_URL}/query`, {
        query: query,
        top_k: 5,
        use_llm: useLLM
      });
      setResult(res.data);
      fetchStats();
    } catch (err) {
      alert("Query failed. Ensure a document is uploaded.");
    } finally {
      setLoadingQuery(false);
    }
  };

  const purgeMemory = async () => {
    try {
      await axios.post(`${API_URL}/purge`);
      fetchStats();
      setResult(null);
    } catch (err) {
      console.error("Failed to purge", err);
    }
  };

  return (
    <>
      <div className="bg-orbs">
        <div className="orb-1"></div>
        <div className="orb-2"></div>
      </div>
      
      <div className="app-container">
        {/* Sidebar Control Panel */}
        <aside className="sidebar glass-panel">
          <div style={{display: 'flex', alignItems: 'center', gap: '16px', marginBottom: '24px'}}>
            <Cpu size={32} color="var(--neon-cyan)" />
            <h1>NEXUS_AI</h1>
          </div>

          <div>
            <h3>Data Ingestion Hub</h3>
            <div style={{ marginTop: '20px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <input 
                type="file" 
                accept=".pdf,.docx,.pptx,.txt"
                onChange={(e) => setFile(e.target.files[0])}
              />
              <button 
                onClick={handleUpload} 
                disabled={!file || uploading}
              >
                {uploading ? <Loader2 className="spinner" size={18} /> : <UploadCloud size={18} />}
                {uploading ? 'UPLOADING...' : 'INITIATE UPLOAD'}
              </button>
            </div>
          </div>

          <div style={{ marginTop: 'auto' }}>
            {/* OpenAI Toggle */}
            <div style={{ marginBottom: '20px', padding: '16px', border: '1px solid var(--border)', borderRadius: '8px', background: 'rgba(0,0,0,0.3)' }}>
              <h3 style={{ margin: '0 0 12px 0' }}>INFERENCE_ENGINE</h3>
              <label style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', cursor: 'pointer' }}>
                <span style={{ fontSize: '0.85rem', color: useLLM ? 'var(--neon-cyan)' : 'var(--text-muted)' }}>
                  {useLLM ? 'GPT-4o-mini ACTIVE' : 'EXTRACTIVE MODE'}
                </span>
                <div
                  onClick={() => setUseLLM(prev => !prev)}
                  style={{
                    width: '48px', height: '26px',
                    background: useLLM ? 'var(--neon-cyan)' : 'rgba(255,255,255,0.1)',
                    borderRadius: '13px',
                    cursor: 'pointer',
                    position: 'relative',
                    transition: 'background 0.3s ease',
                    boxShadow: useLLM ? '0 0 10px var(--neon-cyan)' : 'none'
                  }}
                >
                  <div style={{
                    position: 'absolute', top: '3px',
                    left: useLLM ? '25px' : '3px',
                    width: '20px', height: '20px',
                    background: '#fff',
                    borderRadius: '50%',
                    transition: 'left 0.3s ease',
                    boxShadow: '0 2px 4px rgba(0,0,0,0.3)'
                  }} />
                </div>
              </label>
            </div>

            <button className="secondary" onClick={purgeMemory} style={{width: '100%'}}>
              <RefreshCw size={18} />
              PURGE CONTEXT
            </button>
          </div>
        </aside>

        {/* Main Content Area */}
        <main className="main-content">
          <header>
            <h2>SYSTEM_TELEMETRY</h2>
            <div className="metrics-grid" style={{marginTop: '24px'}}>
              <div className="metric-card glass-panel fade-in" style={{animationDelay: '0.1s', borderTopColor: stats.status === 'ONLINE' ? 'var(--neon-cyan)' : '#ef4444'}}>
                <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
                  <span className="label">Neural DB Status</span>
                  {stats.status === 'ONLINE' ? <CheckCircle2 size={18} color="var(--neon-cyan)" /> : <Activity size={18} color="#ef4444" />}
                </div>
                <span className="value" style={{color: stats.status === 'ONLINE' ? 'var(--neon-cyan)' : '#ef4444', textShadow: stats.status === 'ONLINE' ? '0 0 10px var(--neon-cyan)' : '0 0 10px #ef4444'}}>
                  {stats.status}
                </span>
              </div>
              
              <div className="metric-card glass-panel fade-in" style={{animationDelay: '0.2s'}}>
                <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
                  <span className="label">Memory Nodes</span>
                  <Database size={18} color="var(--neon-purple)" />
                </div>
                <span className="value">{stats.indexed_chunks.toString().padStart(4, '0')}</span>
              </div>

              <div className="metric-card glass-panel fade-in" style={{animationDelay: '0.3s'}}>
                <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
                  <span className="label">Logic Engine</span>
                  <Cpu size={18} color="var(--neon-purple)" />
                </div>
                <span className="value">GPT-4_MINI</span>
              </div>
            </div>
          </header>

          {/* Query Input */}
          <section className="glass-panel" style={{padding: '32px', marginTop: '24px'}}>
            <h2>COMMAND_INTERFACE</h2>
            <form className="query-section" onSubmit={handleQuery} style={{marginTop: '20px'}}>
              <input 
                type="text" 
                placeholder="> Input natural language query..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <button type="submit" disabled={loadingQuery || stats.status === 'OFFLINE'}>
                {loadingQuery ? <Loader2 className="spinner" size={20} /> : <Search size={20} />}
                EXECUTE
              </button>
            </form>
          </section>

          {/* Results Pane */}
          {result && (
            <section className="results-grid fade-in">
              <div className="answer-box glass-panel">
                <h2>SYNTHESIZED_OUTPUT</h2>
                <div className="typewriter-text" style={{marginTop: '8px'}}>
                  {result.answer}
                </div>
                
                <div style={{ marginTop: 'auto', paddingTop: '24px', borderTop: '1px solid var(--border)' }}>
                  <h3>CONTEXT_RESOLUTION</h3>
                  <code style={{display: 'block', padding: '16px', background: 'rgba(0,0,0,0.5)', border: '1px solid rgba(0, 243, 255, 0.2)', borderRadius: '8px', marginTop: '12px', color: 'var(--neon-cyan)', fontFamily: "'JetBrains Mono', monospace"}}>
                    {'>'} {result.resolved_query}
                  </code>
                </div>
              </div>

              <div className="context-box glass-panel" style={{maxHeight: '600px', overflowY: 'auto'}}>
                <h2>SOURCE_NODES</h2>
                <div style={{display: 'flex', flexDirection: 'column', gap: '16px', marginTop: '12px'}}>
                  {result.hits.map((hit, idx) => (
                    <div key={idx} className="context-item">
                      <div style={{display: 'flex', justifyContent: 'space-between', marginBottom: '12px', color: 'var(--neon-cyan)'}}>
                        <strong style={{fontSize: '0.8rem'}}>NODE_ID: {hit.rank}</strong>
                        <span style={{fontSize: '0.8rem', color: 'var(--neon-purple)'}}>CONFIDENCE: {(hit.score * 100).toFixed(1)}%</span>
                      </div>
                      <div style={{lineHeight: '1.6'}}>
                        {hit.text}
                      </div>
                      <div style={{marginTop: '12px', fontSize: '0.75rem', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '6px'}}>
                        <FileText size={12} /> {hit.source} : PG_{hit.page}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </section>
          )}
        </main>
      </div>
    </>
  );
}

export default App;
