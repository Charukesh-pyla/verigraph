import { useState, useEffect } from 'react';
import { 
  ShieldCheck, 
  Activity, 
  Search, 
  Network, 
  FileCheck2, 
  AlertTriangle, 
  CheckCircle2, 
  Database,
  Cpu,
  Layers,
  ArrowRight,
  Clock,
  MapPin,
  Tag,
  Sparkles
} from 'lucide-react';
import KnowledgeGraphViewer, { KnowledgeGraphData } from './components/KnowledgeGraphViewer';
import EvidenceExplorer, { ClaimEvidenceResult } from './components/EvidenceExplorer';
import VerificationReportView, { FullVerificationResponse } from './components/VerificationReportView';

interface BackendHealth {
  status: string;
  project: string;
  version: string;
  services: {
    api?: string;
    spacy?: string;
    tavily_configured?: string;
  };
}

interface AnalyzedClaim {
  claim: {
    id: string;
    text: string;
    source_sentence: string;
    index: number;
  };
  semantic_roles: {
    predicate: string;
    predicate_lemma: string;
    agent?: string;
    patient?: string;
    recipient?: string;
    temporal?: string;
    location?: string;
    manner?: string;
    negation?: string;
    is_passive: boolean;
  };
  event: {
    event_type: string;
    trigger: string;
    participants: string[];
    main_action: string;
  };
  attributes: {
    time?: string;
    years: string[];
    location?: string;
    numbers: string[];
    polarity: string;
  };
}

export default function App() {
  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [loadingHealth, setLoadingHealth] = useState<boolean>(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'dashboard' | 'verify' | 'evidence' | 'graph' | 'report'>('dashboard');

  // Input & Pipeline state
  const [inputText, setInputText] = useState<string>(
    "Marie Curie discovered radium in 1898 in Paris. She received the Nobel Prize in Chemistry in 1911."
  );
  const [analyzing, setAnalyzing] = useState<boolean>(false);
  const [analyzedClaims, setAnalyzedClaims] = useState<AnalyzedClaim[]>([]);
  const [claimGraphs, setClaimGraphs] = useState<KnowledgeGraphData[]>([]);
  const [evidenceResults, setEvidenceResults] = useState<ClaimEvidenceResult[]>([]);
  const [verificationReport, setVerificationReport] = useState<FullVerificationResponse | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  useEffect(() => {
    fetch('/api/health')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
        return res.json();
      })
      .then((data) => {
        setHealth(data);
        setLoadingHealth(false);
      })
      .catch((err) => {
        setErrorMsg(err.message || 'Failed to connect to VeriGraph backend');
        setLoadingHealth(false);
      });
  }, []);

  const handleRunAnalysis = async () => {
    if (!inputText.trim()) return;
    setAnalyzing(true);
    setAnalysisError(null);

    try {
      // 1. Fetch Full Verification Pipeline
      const resVerify = await fetch('/api/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: inputText }),
      });

      if (!resVerify.ok) {
        const errorData = await resVerify.json().catch(() => ({}));
        throw new Error(errorData.detail || `Server error (${resVerify.status})`);
      }

      const verifyData: FullVerificationResponse = await resVerify.json();
      setVerificationReport(verifyData);
      
      // Update pipeline slices
      if (verifyData.analyzed_claims && verifyData.analyzed_claims.length > 0) {
        setAnalyzedClaims(verifyData.analyzed_claims as any);
      }
      setClaimGraphs(verifyData.results.map((r) => r.claim_graph));

      // Build evidence explorer items from top evidence
      const evList: ClaimEvidenceResult[] = verifyData.results.map((r) => ({
        claim_id: r.claim_id,
        claim_text: r.claim_text,
        search_query: r.claim_text,
        sources_count: r.source_url ? 1 : 0,
        sources: r.source_url ? [{
          title: r.source_title || 'Authoritative Source',
          url: r.source_url,
          snippet: r.top_evidence?.passage.text || '',
        }] : [],
        passages_count: r.top_evidence ? 1 : 0,
        ranked_passages: r.top_evidence ? [r.top_evidence] : [],
      }));
      setEvidenceResults(evList);

    } catch (err: any) {
      setAnalysisError(err.message || 'Failed to run verification pipeline');
    } finally {
      setAnalyzing(false);
    }
  };

  const claimTextsMap = analyzedClaims.reduce((acc, curr) => {
    acc[curr.claim.id] = curr.claim.text;
    return acc;
  }, {} as Record<string, string>);

  const isTavilyReady = health?.services?.tavily_configured === 'yes';

  return (
    <div className="min-h-screen flex flex-col bg-[#0B0F19] text-gray-100 font-sans">
      {/* Top Navigation */}
      <header className="border-b border-gray-800 bg-[#0E1322] px-6 py-4 flex items-center justify-between sticky top-0 z-50">
        <div className="flex items-center space-x-3">
          <div className="h-9 w-9 rounded-lg bg-blue-600/20 border border-blue-500/30 flex items-center justify-center text-blue-400">
            <Network className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-bold text-lg tracking-tight text-white">VeriGraph</span>
              <span className="text-xs px-2 py-0.5 rounded bg-blue-500/10 text-blue-400 border border-blue-500/20 font-mono">
                v1.0.0
              </span>
            </div>
            <p className="text-xs text-gray-400">Semantic Role & Knowledge Graph LLM Verification</p>
          </div>
        </div>

        {/* Backend & Tavily Status Badges */}
        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-2 text-xs bg-gray-900 border border-gray-800 px-3 py-1.5 rounded-full">
            <span className="relative flex h-2 w-2">
              <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${
                health?.status === 'healthy' ? 'bg-emerald-400' : 'bg-red-400'
              }`} />
              <span className={`relative inline-flex rounded-full h-2 w-2 ${
                health?.status === 'healthy' ? 'bg-emerald-500' : 'bg-red-500'
              }`} />
            </span>
            <span className="text-gray-300">
              Backend: {loadingHealth ? 'Checking...' : health?.status === 'healthy' ? 'Online' : 'Offline'}
            </span>
            {health?.services?.spacy === 'ready' && (
              <span className="border-l border-gray-700 pl-2 text-emerald-400 font-mono text-[11px]">
                NLP Ready
              </span>
            )}
            <span className="border-l border-gray-700 pl-2 font-mono text-[11px] text-gray-400">
              Tavily: {isTavilyReady ? <span className="text-emerald-400">Connected</span> : <span className="text-amber-400">Key Needed</span>}
            </span>
          </div>
        </div>
      </header>

      {/* Main Container */}
      <div className="flex-1 max-w-7xl w-full mx-auto p-6 space-y-6">
        {errorMsg && (
          <div className="bg-red-950/40 border border-red-800/60 rounded-lg p-3 text-red-300 text-xs flex items-center space-x-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
            <span>Connection Warning: {errorMsg} (ensure the backend FastAPI server is running on port 8000).</span>
          </div>
        )}

        {/* Navigation Tabs */}
        <nav className="flex space-x-2 border-b border-gray-800 pb-3 overflow-x-auto">
          {[
            { id: 'dashboard', label: 'Dashboard', icon: Activity },
            { id: 'verify', label: 'Claim Analysis (NLP Core)', icon: ShieldCheck, badge: analyzedClaims.length > 0 ? analyzedClaims.length : null },
            { id: 'graph', label: 'Knowledge Graph (NetworkX)', icon: Network, badge: claimGraphs.length > 0 ? claimGraphs.length : null },
            { id: 'evidence', label: 'Evidence Explorer (TF-IDF & BM25)', icon: Search, badge: evidenceResults.length > 0 ? evidenceResults.reduce((a, c) => a + c.ranked_passages.length, 0) : null },
            { id: 'report', label: 'Verification Report', icon: FileCheck2, badge: verificationReport ? verificationReport.total_claims : null },
          ].map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as any)}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium whitespace-nowrap transition-all ${
                  isActive
                    ? 'bg-blue-600/10 text-blue-400 border border-blue-500/20 shadow-sm'
                    : 'text-gray-400 hover:text-gray-200 hover:bg-gray-800/40'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{tab.label}</span>
                {tab.badge !== null && tab.badge !== undefined && (
                  <span className="ml-1.5 px-1.5 py-0.5 rounded-full text-[10px] font-mono bg-blue-600 text-white font-bold">
                    {tab.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Dashboard View */}
        {activeTab === 'dashboard' && (
          <div className="space-y-6">
            <div className="bg-gradient-to-br from-gray-900 to-[#10172A] border border-gray-800 rounded-xl p-6 shadow-lg">
              <h2 className="text-xl font-semibold text-white mb-2">
                Structural Semantic Factual Verification
              </h2>
              <p className="text-gray-400 text-sm max-w-3xl leading-relaxed">
                VeriGraph decomposes LLM-generated responses into atomic factual claims, extracts Semantic Roles (SRL),
                events, and contextual attributes, retrieves and ranks external evidence (TF-IDF & BM25), constructs
                dual Knowledge Graphs, and verifies factual claims through semantic graph alignment.
              </p>

              <div className="mt-6 grid grid-cols-1 md:grid-cols-4 gap-4">
                <div className="bg-gray-800/50 border border-gray-700/50 rounded-lg p-4">
                  <div className="text-gray-400 text-xs font-medium uppercase tracking-wider mb-1 flex items-center justify-between">
                    <span>Total Claims</span>
                    <Database className="h-4 w-4 text-blue-400" />
                  </div>
                  <div className="text-2xl font-bold text-white font-mono">
                    {verificationReport ? verificationReport.total_claims : analyzedClaims.length}
                  </div>
                  <div className="text-xs text-gray-500 mt-1">Extracted propositions</div>
                </div>

                <div className="bg-gray-800/50 border border-emerald-900/30 rounded-lg p-4">
                  <div className="text-emerald-400 text-xs font-medium uppercase tracking-wider mb-1 flex items-center justify-between">
                    <span>Supported</span>
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  </div>
                  <div className="text-2xl font-bold text-emerald-400 font-mono">
                    {verificationReport ? verificationReport.supported_count : 0}
                  </div>
                  <div className="text-xs text-gray-500 mt-1">Corroborated by evidence</div>
                </div>

                <div className="bg-gray-800/50 border border-red-900/30 rounded-lg p-4">
                  <div className="text-red-400 text-xs font-medium uppercase tracking-wider mb-1 flex items-center justify-between">
                    <span>Contradicted</span>
                    <AlertTriangle className="h-4 w-4 text-red-400" />
                  </div>
                  <div className="text-2xl font-bold text-red-400 font-mono">
                    {verificationReport ? verificationReport.contradicted_count : 0}
                  </div>
                  <div className="text-xs text-gray-500 mt-1">Factual conflicts identified</div>
                </div>

                <div className="bg-gray-800/50 border border-amber-900/30 rounded-lg p-4">
                  <div className="text-amber-400 text-xs font-medium uppercase tracking-wider mb-1 flex items-center justify-between">
                    <span>Evidence Passages</span>
                    <Search className="h-4 w-4 text-amber-400" />
                  </div>
                  <div className="text-2xl font-bold text-amber-400 font-mono">
                    {evidenceResults.reduce((a, c) => a + c.ranked_passages.length, 0)}
                  </div>
                  <div className="text-xs text-gray-500 mt-1">Dual Ranked (TF-IDF & BM25)</div>
                </div>
              </div>
            </div>

            {/* Quick Action Banner */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
              <div>
                <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                  <Sparkles className="h-4 w-4 text-blue-400" />
                  <span>Start Factual Verification</span>
                </h3>
                <p className="text-xs text-gray-400 mt-1">
                  Run the pipeline on your text to generate NLP frames, knowledge graphs, and verification verdicts.
                </p>
              </div>
              <button
                onClick={() => setActiveTab('verify')}
                className="px-4 py-2 bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold rounded-lg flex items-center space-x-2 transition shadow"
              >
                <span>Open Verification Studio</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

        {/* Claim Analysis & Verification Studio Tab */}
        {activeTab === 'verify' && (
          <div className="space-y-6">
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <h3 className="text-base font-semibold text-white">LLM-Generated Response Input</h3>
                  <p className="text-xs text-gray-400">
                    Paste raw text. VeriGraph decomposes it into atomic factual propositions, extracts semantic roles, constructs knowledge graphs, and retrieves external evidence.
                  </p>
                </div>
                {/* Sample selector buttons */}
                <div className="flex items-center space-x-2 text-xs">
                  <span className="text-gray-500">Presets:</span>
                  <button
                    onClick={() => setInputText("Marie Curie discovered radium in 1898 in Paris. She received the Nobel Prize in Chemistry in 1911.")}
                    className="text-xs text-blue-400 hover:text-blue-300 underline font-medium"
                  >
                    Supported
                  </button>
                  <span className="text-gray-600">|</span>
                  <button
                    onClick={() => setInputText("Marie Curie discovered radium in 1903 in London.")}
                    className="text-xs text-red-400 hover:text-red-300 underline font-medium"
                  >
                    Contradicted
                  </button>
                  <span className="text-gray-600">|</span>
                  <button
                    onClick={() => setInputText("Neil Armstrong walked on the Moon in 1969 during Apollo 11.")}
                    className="text-xs text-emerald-400 hover:text-emerald-300 underline font-medium"
                  >
                    Apollo 11
                  </button>
                </div>
              </div>

              <textarea
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                rows={4}
                placeholder="Enter LLM-generated response to verify..."
                className="w-full bg-gray-950 border border-gray-800 rounded-lg p-4 text-sm text-gray-200 focus:outline-none focus:border-blue-500 font-mono resize-none"
              />

              {analysisError && (
                <div className="text-xs text-red-400 bg-red-950/30 border border-red-900/50 p-3 rounded-lg flex items-center space-x-2">
                  <AlertTriangle className="h-4 w-4 shrink-0" />
                  <span>{analysisError}</span>
                </div>
              )}

              <div className="flex justify-end">
                <button
                  onClick={handleRunAnalysis}
                  disabled={analyzing || !inputText.trim()}
                  className="bg-blue-600 hover:bg-blue-500 disabled:bg-blue-900 text-white px-5 py-2.5 rounded-lg text-sm font-medium flex items-center space-x-2 transition-all shadow-md"
                >
                  {analyzing ? (
                    <>
                      <div className="h-4 w-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                      <span>Running Verification Pipeline (NLP, KG & Evidence)...</span>
                    </>
                  ) : (
                    <>
                      <span>Execute Full Verification Pipeline</span>
                      <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Decomposed & Analyzed Claims Display */}
            {analyzedClaims.length > 0 && (
              <div className="space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                    <Layers className="h-5 w-5 text-blue-400" />
                    <span>Extracted Atomic Claims ({analyzedClaims.length})</span>
                  </h3>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      onClick={() => setActiveTab('graph')}
                      className="text-xs px-3 py-1.5 rounded-lg bg-indigo-600/20 text-indigo-400 border border-indigo-500/30 hover:bg-indigo-600/30 font-medium flex items-center space-x-1.5 transition-all"
                    >
                      <Network className="h-3.5 w-3.5" />
                      <span>View Knowledge Graph</span>
                    </button>
                    <button
                      onClick={() => setActiveTab('evidence')}
                      className="text-xs px-3 py-1.5 rounded-lg bg-blue-600/20 text-blue-400 border border-blue-500/30 hover:bg-blue-600/30 font-medium flex items-center space-x-1.5 transition-all"
                    >
                      <Search className="h-3.5 w-3.5" />
                      <span>View Evidence</span>
                    </button>
                    {verificationReport && (
                      <button
                        onClick={() => setActiveTab('report')}
                        className="text-xs px-3 py-1.5 rounded-lg bg-emerald-600/20 text-emerald-400 border border-emerald-500/30 hover:bg-emerald-600/30 font-medium flex items-center space-x-1.5 transition-all shadow-sm"
                      >
                        <FileCheck2 className="h-3.5 w-3.5" />
                        <span>View Verification Report</span>
                      </button>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4">
                  {analyzedClaims.map((item, idx) => (
                    <div 
                      key={item.claim.id || idx}
                      className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4 shadow-sm"
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center space-x-2">
                          <span className="text-xs font-mono font-bold text-blue-400 bg-blue-500/10 px-2.5 py-1 rounded border border-blue-500/20">
                            {item.claim.id.toUpperCase()}
                          </span>
                          <span className="text-xs text-gray-400 font-mono">
                            Event: <span className="text-indigo-400 font-semibold">{item.event.event_type}</span>
                          </span>
                        </div>
                        <span className="text-xs px-2 py-0.5 rounded bg-gray-800 text-gray-300 font-mono">
                          Polarity: {item.attributes.polarity}
                        </span>
                      </div>

                      <div className="bg-gray-950/70 border border-gray-800/80 rounded-lg p-3">
                        <div className="text-xs text-gray-400 mb-1">Atomic Claim Proposition:</div>
                        <p className="text-sm font-medium text-white italic">
                          "{item.claim.text}"
                        </p>
                      </div>

                      {/* NLP Core Breakdown */}
                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                        <div className="bg-gray-950/80 border border-gray-800/80 rounded-lg p-3 space-y-1.5">
                          <div className="font-semibold text-gray-300 flex items-center space-x-1.5 mb-1">
                            <ShieldCheck className="h-3.5 w-3.5 text-blue-400" />
                            <span>PropBank SRL Roles</span>
                          </div>
                          <div>
                            <span className="text-gray-500">ARG0 (Agent): </span>
                            <span className="text-blue-300 font-medium">{item.semantic_roles.agent || "—"}</span>
                          </div>
                          <div>
                            <span className="text-gray-500">Predicate: </span>
                            <span className="text-emerald-400 font-medium">{item.semantic_roles.predicate} ({item.semantic_roles.predicate_lemma})</span>
                          </div>
                          <div>
                            <span className="text-gray-500">ARG1 (Theme/Patient): </span>
                            <span className="text-indigo-300 font-medium">{item.semantic_roles.patient || "—"}</span>
                          </div>
                          {item.semantic_roles.recipient && (
                            <div>
                              <span className="text-gray-500">ARG2 (Recipient): </span>
                              <span className="text-amber-300 font-medium">{item.semantic_roles.recipient}</span>
                            </div>
                          )}
                        </div>

                        <div className="bg-gray-950/80 border border-gray-800/80 rounded-lg p-3 space-y-1.5">
                          <div className="font-semibold text-gray-300 flex items-center space-x-1.5 mb-1">
                            <Tag className="h-3.5 w-3.5 text-purple-400" />
                            <span>Factual Attributes</span>
                          </div>
                          <div className="flex items-center space-x-1.5">
                            <Clock className="h-3.5 w-3.5 text-gray-500" />
                            <span className="text-gray-500">Temporal/Years: </span>
                            <span className="text-yellow-400 font-mono">
                              {item.attributes.years.length > 0 ? item.attributes.years.join(', ') : item.attributes.time || "—"}
                            </span>
                          </div>
                          <div className="flex items-center space-x-1.5">
                            <MapPin className="h-3.5 w-3.5 text-gray-500" />
                            <span className="text-gray-500">Location: </span>
                            <span className="text-pink-300">{item.attributes.location || "—"}</span>
                          </div>
                          <div>
                            <span className="text-gray-500">Numbers: </span>
                            <span className="text-gray-300 font-mono">
                              {item.attributes.numbers.length > 0 ? item.attributes.numbers.join(', ') : "—"}
                            </span>
                          </div>
                        </div>

                        <div className="bg-gray-950/80 border border-gray-800/80 rounded-lg p-3 space-y-1.5">
                          <div className="font-semibold text-gray-300 flex items-center space-x-1.5 mb-1">
                            <Cpu className="h-3.5 w-3.5 text-emerald-400" />
                            <span>Event Representation</span>
                          </div>
                          <div>
                            <span className="text-gray-500">Action: </span>
                            <span className="text-white font-medium">{item.event.main_action}</span>
                          </div>
                          <div>
                            <span className="text-gray-500">Trigger: </span>
                            <span className="text-gray-300">{item.event.trigger}</span>
                          </div>
                          <div>
                            <span className="text-gray-500">Participants: </span>
                            <span className="text-cyan-300">
                              {item.event.participants.join(', ') || "—"}
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Knowledge Graph View (Phase 3) */}
        {activeTab === 'graph' && (
          <KnowledgeGraphViewer graphs={claimGraphs} claimTexts={claimTextsMap} />
        )}

        {/* Evidence Explorer View (Phase 4) */}
        {activeTab === 'evidence' && (
          <EvidenceExplorer 
            evidenceResults={evidenceResults} 
            tavilyConfigured={isTavilyReady} 
          />
        )}

        {/* Verification Report View (Phase 5, 6, 7) */}
        {activeTab === 'report' && (
          <VerificationReportView report={verificationReport} />
        )}
      </div>
    </div>
  );
}
