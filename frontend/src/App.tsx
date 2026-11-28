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
  UserCheck
} from 'lucide-react';
import KnowledgeGraphViewer, { KnowledgeGraphData } from './components/KnowledgeGraphViewer';
import EvidenceExplorer, { ClaimEvidenceResult } from './components/EvidenceExplorer';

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
      // 1. Fetch Analyzed Claims (SRL, Event, Attributes)
      const resClaims = await fetch('/api/analyze-claims', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: inputText }),
      });

      if (!resClaims.ok) {
        const errorData = await resClaims.json().catch(() => ({}));
        throw new Error(errorData.detail || `Server error (${resClaims.status})`);
      }

      const claimsData: AnalyzedClaim[] = await resClaims.json();
      setAnalyzedClaims(claimsData);

      // 2. Fetch Knowledge Graphs for all claims
      const resGraphs = await fetch('/api/build-graphs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: inputText }),
      });

      if (resGraphs.ok) {
        const graphsData: KnowledgeGraphData[] = await resGraphs.json();
        setClaimGraphs(graphsData);
      }

      // 3. Fetch Evidence Retrieval & Dual Ranking
      const resEvidence = await fetch('/api/retrieve-evidence', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: inputText }),
      });

      if (resEvidence.ok) {
        const evidenceData: ClaimEvidenceResult[] = await resEvidence.json();
        setEvidenceResults(evidenceData);
      }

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
        <nav className="flex space-x-2 border-b border-gray-800 pb-3">
          {[
            { id: 'dashboard', label: 'Dashboard', icon: Activity },
            { id: 'verify', label: 'Claim Analysis (NLP Core)', icon: ShieldCheck },
            { id: 'graph', label: 'Knowledge Graph (NetworkX)', icon: Network, badge: claimGraphs.length > 0 ? claimGraphs.length : null },
            { id: 'evidence', label: 'Evidence Explorer (TF-IDF & BM25)', icon: Search, badge: evidenceResults.length > 0 ? evidenceResults.reduce((a, c) => a + c.ranked_passages.length, 0) : null },
            { id: 'report', label: 'Verification Report', icon: FileCheck2 },
          ].map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id as any)}
                className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-sm font-medium transition-all ${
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
                    <span>Total Claims Extracted</span>
                    <Database className="h-4 w-4 text-blue-400" />
                  </div>
                  <div className="text-2xl font-bold text-white font-mono">{analyzedClaims.length}</div>
                  <div className="text-xs text-gray-500 mt-1">Ready for verification</div>
                </div>

                <div className="bg-gray-800/50 border border-emerald-900/30 rounded-lg p-4">
                  <div className="text-emerald-400 text-xs font-medium uppercase tracking-wider mb-1 flex items-center justify-between">
                    <span>Supported</span>
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  </div>
                  <div className="text-2xl font-bold text-emerald-400 font-mono">0</div>
                  <div className="text-xs text-gray-500 mt-1">Phase 5 classification</div>
                </div>

                <div className="bg-gray-800/50 border border-red-900/30 rounded-lg p-4">
                  <div className="text-red-400 text-xs font-medium uppercase tracking-wider mb-1 flex items-center justify-between">
                    <span>Contradicted</span>
                    <AlertTriangle className="h-4 w-4 text-red-400" />
                  </div>
                  <div className="text-2xl font-bold text-red-400 font-mono">0</div>
                  <div className="text-xs text-gray-500 mt-1">Phase 5 classification</div>
                </div>

                <div className="bg-gray-800/50 border border-amber-900/30 rounded-lg p-4">
                  <div className="text-amber-400 text-xs font-medium uppercase tracking-wider mb-1 flex items-center justify-between">
                    <span>Evidence Passages Ranked</span>
                    <Search className="h-4 w-4 text-amber-400" />
                  </div>
                  <div className="text-2xl font-bold text-amber-400 font-mono">
                    {evidenceResults.reduce((a, c) => a + c.ranked_passages.length, 0)}
                  </div>
                  <div className="text-xs text-gray-500 mt-1">Via TF-IDF & BM25</div>
                </div>
              </div>
            </div>

            {/* Pipeline Architecture Guide */}
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
              <h3 className="text-base font-semibold text-white mb-4 flex items-center space-x-2">
                <Cpu className="h-5 w-5 text-blue-400" />
                <span>Verification Pipeline Architecture</span>
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-5 gap-3 text-xs">
                {[
                  { step: '1. Claim Decomposition', desc: 'Syntax dependency & clause segmentation into atomic claims', status: 'Implemented' },
                  { step: '2. SRL & Event Extraction', desc: 'Extracts Predicate, ARG0, ARG1, ARG2, Time, Loc & Events', status: 'Implemented' },
                  { step: '3. Claim Knowledge Graph', desc: 'NetworkX directed semantic role graph representation', status: 'Implemented' },
                  { step: '4. Evidence Retrieval & Ranking', desc: 'Tavily web retrieval, TF-IDF and BM25 passage ranking', status: 'Implemented' },
                  { step: '5. Graph Alignment & Verdict', desc: 'Dual graph alignment with explainable decisions', status: 'Phase 5' },
                ].map((item, i) => (
                  <div key={i} className="bg-gray-800/40 border border-gray-700/40 rounded-lg p-3 relative">
                    <div className="font-semibold text-blue-400 mb-1">{item.step}</div>
                    <div className="text-gray-400 leading-relaxed">{item.desc}</div>
                    <span className={`inline-block mt-2 text-[10px] px-1.5 py-0.5 rounded font-mono ${
                      item.status === 'Implemented' ? 'bg-emerald-950/80 text-emerald-400 border border-emerald-800/60' : 'bg-gray-800 text-gray-400'
                    }`}>
                      {item.status}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Claim Analysis View */}
        {activeTab === 'verify' && (
          <div className="space-y-6">
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-base font-semibold text-white">LLM-Generated Response Input</h3>
                  <p className="text-xs text-gray-400">
                    Paste raw text. VeriGraph decomposes it into atomic factual propositions, extracts semantic roles, constructs knowledge graphs, and retrieves external evidence.
                  </p>
                </div>
                <button
                  onClick={() => setInputText("Marie Curie discovered radium in 1898 in Paris. She received the Nobel Prize in Chemistry in 1911.")}
                  className="text-xs text-blue-400 hover:text-blue-300 underline"
                >
                  Load Sample Text
                </button>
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
                  className="bg-blue-600 hover:bg-blue-500 disabled:bg-blue-900 text-white px-5 py-2 rounded-lg text-sm font-medium flex items-center space-x-2 transition-all shadow-md"
                >
                  {analyzing ? (
                    <>
                      <div className="h-4 w-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                      <span>Processing Full Verification Pipeline...</span>
                    </>
                  ) : (
                    <>
                      <span>Execute Pipeline (NLP, Graph & Evidence)</span>
                      <ArrowRight className="h-4 w-4" />
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Decomposed & Analyzed Claims Display */}
            {analyzedClaims.length > 0 && (
              <div className="space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-base font-semibold text-white flex items-center space-x-2">
                    <Layers className="h-5 w-5 text-blue-400" />
                    <span>Extracted Atomic Claims ({analyzedClaims.length})</span>
                  </h3>
                  <div className="flex items-center space-x-2">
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
                      <span>View Evidence & Rankings</span>
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4">
                  {analyzedClaims.map((item, idx) => (
                    <div 
                      key={item.claim.id} 
                      className="bg-gray-900 border border-gray-800 hover:border-gray-700 rounded-xl p-5 space-y-4 transition-all"
                    >
                      <div className="flex items-start justify-between border-b border-gray-800 pb-3">
                        <div className="space-y-1">
                          <div className="flex items-center space-x-2">
                            <span className="text-xs font-mono px-2 py-0.5 rounded bg-blue-950 text-blue-400 border border-blue-800/60 font-semibold">
                              {item.claim.id}
                            </span>
                            <span className="text-xs px-2 py-0.5 rounded bg-purple-950 text-purple-300 border border-purple-800/60">
                              Event: {item.event.event_type}
                            </span>
                            {item.semantic_roles.is_passive && (
                              <span className="text-xs px-2 py-0.5 rounded bg-amber-950 text-amber-300 border border-amber-800/60">
                                Passive Voice
                              </span>
                            )}
                            <span className={`text-xs px-2 py-0.5 rounded font-mono ${
                              item.attributes.polarity === 'positive' 
                                ? 'bg-emerald-950/80 text-emerald-400 border border-emerald-800/60' 
                                : 'bg-red-950/80 text-red-400 border border-red-800/60'
                            }`}>
                              Polarity: {item.attributes.polarity}
                            </span>
                          </div>
                          <p className="text-sm font-medium text-white pt-1">"{item.claim.text}"</p>
                        </div>
                        <span className="text-xs text-gray-500 font-mono">Claim #{idx + 1}</span>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
                        <div className="bg-gray-950/80 border border-gray-800/80 rounded-lg p-3 space-y-1.5">
                          <div className="font-semibold text-gray-300 flex items-center space-x-1.5 mb-1">
                            <UserCheck className="h-3.5 w-3.5 text-blue-400" />
                            <span>Core Roles (PropBank)</span>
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

        {/* Placeholders for upcoming phases */}
        {activeTab === 'report' && (
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 text-center space-y-4">
            <div className="h-12 w-12 rounded-full bg-blue-600/10 text-blue-400 flex items-center justify-center mx-auto">
              <FileCheck2 className="h-6 w-6" />
            </div>
            <h3 className="text-lg font-medium text-white">Verification Engine & Final Report</h3>
            <p className="text-sm text-gray-400 max-w-md mx-auto">
              Upcoming Phase 5 & 6: Graph Alignment, Verdict Classification (SUPPORTED, CONTRADICTED, INSUFFICIENT EVIDENCE), and Explainable Verification Report.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
