import { useState } from 'react';
import { 
  CheckCircle2, 
  AlertTriangle, 
  HelpCircle, 
  ExternalLink, 
  Download, 
  Network, 
  Layers, 
  FileText, 
  Percent,
  Check,
  X,
  ShieldAlert
} from 'lucide-react';
import KnowledgeGraphViewer, { KnowledgeGraphData } from './KnowledgeGraphViewer';

export type VerificationVerdict = 'SUPPORTED' | 'CONTRADICTED' | 'INSUFFICIENT EVIDENCE';

export interface GraphAlignmentResult {
  claim_id: string;
  matched_components: string[];
  mismatched_components: string[];
  entity_match: boolean;
  predicate_match: boolean;
  event_type_match: boolean;
  temporal_match?: boolean | null;
  location_match?: boolean | null;
  polarity_match: boolean;
  alignment_score: number;
  alignment_details: Record<string, any>;
}

export interface ClaimVerificationResult {
  claim_id: string;
  claim_text: string;
  verdict: VerificationVerdict;
  confidence: number;
  explanation: string;
  claim_graph: KnowledgeGraphData;
  evidence_graph?: KnowledgeGraphData | null;
  alignment: GraphAlignmentResult;
  top_evidence?: {
    passage: {
      id: string;
      text: string;
      source_url: string;
      source_title: string;
      word_count: number;
    };
    tfidf_score: number;
    bm25_score: number;
    combined_score: number;
    rank: number;
  } | null;
  source_url?: string | null;
  source_title?: string | null;
}

export interface FullVerificationResponse {
  original_text: string;
  total_claims: number;
  supported_count: number;
  contradicted_count: number;
  insufficient_evidence_count: number;
  results: ClaimVerificationResult[];
  analyzed_claims?: any[];
}

interface VerificationReportViewProps {
  report: FullVerificationResponse | null;
  onNavigateToTab?: (tab: string) => void;
}

export default function VerificationReportView({ report }: VerificationReportViewProps) {
  const [selectedClaimIndex, setSelectedClaimIndex] = useState<number>(0);
  const [activeGraphMode, setActiveGraphMode] = useState<'claim' | 'evidence'>('claim');

  if (!report || report.results.length === 0) {
    return (
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-12 text-center space-y-4">
        <div className="h-14 w-14 rounded-full bg-blue-600/10 text-blue-400 flex items-center justify-center mx-auto">
          <FileText className="h-7 w-7" />
        </div>
        <h3 className="text-lg font-semibold text-white">No Verification Report Generated Yet</h3>
        <p className="text-sm text-gray-400 max-w-md mx-auto">
          Enter an LLM-generated response in the Claim Analysis tab and click "Run Full Verification" to perform
          semantic role labeling, external Tavily retrieval, dual-ranking, and knowledge graph alignment.
        </p>
      </div>
    );
  }

  const currentResult = report.results[selectedClaimIndex] || report.results[0];

  const handleExportJSON = () => {
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(report, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute('href', dataStr);
    downloadAnchor.setAttribute('download', `verigraph_report_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  const getVerdictBadge = (verdict: VerificationVerdict) => {
    switch (verdict) {
      case 'SUPPORTED':
        return (
          <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
            <CheckCircle2 className="h-3.5 w-3.5" />
            <span>SUPPORTED</span>
          </span>
        );
      case 'CONTRADICTED':
        return (
          <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-red-500/10 text-red-400 border border-red-500/30">
            <AlertTriangle className="h-3.5 w-3.5" />
            <span>CONTRADICTED</span>
          </span>
        );
      case 'INSUFFICIENT EVIDENCE':
      default:
        return (
          <span className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/30">
            <HelpCircle className="h-3.5 w-3.5" />
            <span>INSUFFICIENT EVIDENCE</span>
          </span>
        );
    }
  };

  return (
    <div className="space-y-6">
      {/* Executive Summary Stats */}
      <div className="bg-gradient-to-br from-gray-900 to-[#10172A] border border-gray-800 rounded-xl p-6 shadow-xl">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-gray-800">
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-xs font-mono font-semibold px-2 py-0.5 rounded bg-blue-500/20 text-blue-400 border border-blue-500/30">
                AUDIT REPORT
              </span>
              <h2 className="text-xl font-bold text-white tracking-tight">Factual Verification Summary</h2>
            </div>
            <p className="text-xs text-gray-400 mt-1 max-w-2xl">
              Deterministic verification generated via PropBank Semantic Role Labeling, Tavily web extraction, dual TF-IDF/BM25 ranking, and NetworkX Knowledge Graph alignment.
            </p>
          </div>

          <button
            onClick={handleExportJSON}
            className="flex items-center space-x-2 px-4 py-2 bg-gray-800 hover:bg-gray-700 text-gray-200 text-xs font-medium rounded-lg border border-gray-700 transition shadow-sm"
          >
            <Download className="h-3.5 w-3.5 text-blue-400" />
            <span>Download Report (JSON)</span>
          </button>
        </div>

        {/* Aggregate Metrics Grid */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-6">
          <div className="bg-gray-800/40 border border-gray-700/40 rounded-lg p-4">
            <div className="text-xs font-medium text-gray-400 uppercase tracking-wider mb-1">Total Claims</div>
            <div className="text-2xl font-bold font-mono text-white">{report.total_claims}</div>
            <div className="text-[11px] text-gray-500 mt-1">Extracted propositions</div>
          </div>

          <div className="bg-emerald-950/20 border border-emerald-900/30 rounded-lg p-4">
            <div className="text-xs font-medium text-emerald-400 uppercase tracking-wider mb-1 flex items-center justify-between">
              <span>Supported</span>
              <CheckCircle2 className="h-4 w-4" />
            </div>
            <div className="text-2xl font-bold font-mono text-emerald-400">{report.supported_count}</div>
            <div className="text-[11px] text-emerald-500/70 mt-1">
              {report.total_claims > 0 ? Math.round((report.supported_count / report.total_claims) * 100) : 0}% corroborated
            </div>
          </div>

          <div className="bg-red-950/20 border border-red-900/30 rounded-lg p-4">
            <div className="text-xs font-medium text-red-400 uppercase tracking-wider mb-1 flex items-center justify-between">
              <span>Contradicted</span>
              <AlertTriangle className="h-4 w-4" />
            </div>
            <div className="text-2xl font-bold font-mono text-red-400">{report.contradicted_count}</div>
            <div className="text-[11px] text-red-500/70 mt-1">Factual conflicts identified</div>
          </div>

          <div className="bg-amber-950/20 border border-amber-900/30 rounded-lg p-4">
            <div className="text-xs font-medium text-amber-400 uppercase tracking-wider mb-1 flex items-center justify-between">
              <span>Insufficient Ev.</span>
              <HelpCircle className="h-4 w-4" />
            </div>
            <div className="text-2xl font-bold font-mono text-amber-400">{report.insufficient_evidence_count}</div>
            <div className="text-[11px] text-amber-500/70 mt-1">Unsubstantiated in sources</div>
          </div>
        </div>
      </div>

      {/* Claim Detail Section */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Claim Selector */}
        <div className="lg:col-span-4 space-y-3">
          <div className="text-xs font-semibold text-gray-400 uppercase tracking-wider px-1">
            Atomic Claims ({report.results.length})
          </div>

          <div className="space-y-2.5">
            {report.results.map((res, idx) => {
              const isSelected = idx === selectedClaimIndex;
              return (
                <button
                  key={res.claim_id}
                  onClick={() => {
                    setSelectedClaimIndex(idx);
                    setActiveGraphMode('claim');
                  }}
                  className={`w-full text-left p-3.5 rounded-xl border transition-all ${
                    isSelected
                      ? 'bg-gray-800/90 border-blue-500 shadow-md ring-1 ring-blue-500/30'
                      : 'bg-gray-900/70 border-gray-800/80 hover:bg-gray-800/50 hover:border-gray-700'
                  }`}
                >
                  <div className="flex items-center justify-between mb-2">
                    <span className="font-mono text-xs font-bold text-gray-300 uppercase">
                      {res.claim_id}
                    </span>
                    {getVerdictBadge(res.verdict)}
                  </div>
                  <p className="text-xs text-gray-200 font-medium line-clamp-2 leading-relaxed">
                    "{res.claim_text}"
                  </p>
                  <div className="mt-2.5 flex items-center justify-between text-[11px] text-gray-400 font-mono">
                    <span>Alignment: {Math.round(res.alignment.alignment_score * 100)}%</span>
                    <span>Conf: {Math.round(res.confidence * 100)}%</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Right Column: In-Depth Verification Details */}
        <div className="lg:col-span-8 space-y-5">
          {/* Active Claim Header Card */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 shadow-lg space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center space-x-2">
                <span className="text-xs font-mono font-bold text-blue-400 bg-blue-500/10 px-2 py-0.5 rounded border border-blue-500/20">
                  {currentResult.claim_id.toUpperCase()}
                </span>
                <span className="text-sm font-semibold text-white">Verification Decision</span>
              </div>
              <div className="flex items-center space-x-3">
                <div className="text-xs font-mono text-gray-400 flex items-center space-x-1">
                  <Percent className="h-3 w-3 text-blue-400" />
                  <span>Confidence: </span>
                  <span className="text-white font-bold">{Math.round(currentResult.confidence * 100)}%</span>
                </div>
                {getVerdictBadge(currentResult.verdict)}
              </div>
            </div>

            <div className="bg-gray-950/80 border border-gray-800/80 rounded-lg p-3.5">
              <div className="text-xs text-gray-400 mb-1">Target Proposition:</div>
              <p className="text-sm font-medium text-white italic">
                "{currentResult.claim_text}"
              </p>
            </div>

            {/* Explanation Section */}
            <div className={`p-4 rounded-lg border text-xs leading-relaxed ${
              currentResult.verdict === 'SUPPORTED'
                ? 'bg-emerald-950/20 border-emerald-800/40 text-emerald-200'
                : currentResult.verdict === 'CONTRADICTED'
                ? 'bg-red-950/20 border-red-800/40 text-red-200'
                : 'bg-amber-950/20 border-amber-800/40 text-amber-200'
            }`}>
              <div className="font-semibold mb-1 flex items-center space-x-1.5">
                {currentResult.verdict === 'SUPPORTED' ? (
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                ) : currentResult.verdict === 'CONTRADICTED' ? (
                  <ShieldAlert className="h-4 w-4 text-red-400" />
                ) : (
                  <HelpCircle className="h-4 w-4 text-amber-400" />
                )}
                <span>Deterministic Explainable Reasoning</span>
              </div>
              <p className="text-gray-200">{currentResult.explanation}</p>
            </div>

            {/* Evidence Provenance Card */}
            {currentResult.source_url && (
              <div className="bg-gray-950 border border-gray-800/90 rounded-lg p-3 flex items-center justify-between text-xs">
                <div className="flex items-center space-x-2 truncate mr-3">
                  <FileText className="h-4 w-4 text-blue-400 shrink-0" />
                  <span className="text-gray-400 shrink-0">Source Provenance:</span>
                  <span className="text-gray-200 font-medium truncate">
                    {currentResult.source_title || currentResult.source_url}
                  </span>
                </div>
                <a
                  href={currentResult.source_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center space-x-1 text-blue-400 hover:text-blue-300 font-medium shrink-0 transition"
                >
                  <span>Open URL</span>
                  <ExternalLink className="h-3 w-3" />
                </a>
              </div>
            )}
          </div>

          {/* Graph Alignment Component Inspector */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 shadow-lg space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <Network className="h-4 w-4 text-blue-400" />
                <h3 className="text-sm font-semibold text-white">Semantic Knowledge Graph Alignment</h3>
              </div>
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-gray-800 text-gray-300 border border-gray-700">
                Score: {Math.round(currentResult.alignment.alignment_score * 100)}%
              </span>
            </div>

            {/* Feature Alignment Matrix Badges */}
            <div className="grid grid-cols-2 md:grid-cols-3 gap-2.5 text-xs font-mono">
              <div className="flex items-center justify-between p-2 rounded bg-gray-950 border border-gray-800">
                <span className="text-gray-400">Actor / Entity:</span>
                {currentResult.alignment.entity_match ? (
                  <span className="text-emerald-400 font-bold flex items-center space-x-1">
                    <Check className="h-3 w-3" /> <span>MATCH</span>
                  </span>
                ) : (
                  <span className="text-red-400 font-bold flex items-center space-x-1">
                    <X className="h-3 w-3" /> <span>MISMATCH</span>
                  </span>
                )}
              </div>

              <div className="flex items-center justify-between p-2 rounded bg-gray-950 border border-gray-800">
                <span className="text-gray-400">Action Predicate:</span>
                {currentResult.alignment.predicate_match ? (
                  <span className="text-emerald-400 font-bold flex items-center space-x-1">
                    <Check className="h-3 w-3" /> <span>MATCH</span>
                  </span>
                ) : (
                  <span className="text-red-400 font-bold flex items-center space-x-1">
                    <X className="h-3 w-3" /> <span>MISMATCH</span>
                  </span>
                )}
              </div>

              <div className="flex items-center justify-between p-2 rounded bg-gray-950 border border-gray-800">
                <span className="text-gray-400">Event Category:</span>
                {currentResult.alignment.event_type_match ? (
                  <span className="text-emerald-400 font-bold flex items-center space-x-1">
                    <Check className="h-3 w-3" /> <span>MATCH</span>
                  </span>
                ) : (
                  <span className="text-gray-500 font-bold">NEUTRAL</span>
                )}
              </div>

              <div className="flex items-center justify-between p-2 rounded bg-gray-950 border border-gray-800">
                <span className="text-gray-400">Temporal / Year:</span>
                {currentResult.alignment.temporal_match === true ? (
                  <span className="text-emerald-400 font-bold flex items-center space-x-1">
                    <Check className="h-3 w-3" /> <span>MATCH</span>
                  </span>
                ) : currentResult.alignment.temporal_match === false ? (
                  <span className="text-red-400 font-bold flex items-center space-x-1">
                    <X className="h-3 w-3" /> <span>CONFLICT</span>
                  </span>
                ) : (
                  <span className="text-gray-500">N/A</span>
                )}
              </div>

              <div className="flex items-center justify-between p-2 rounded bg-gray-950 border border-gray-800">
                <span className="text-gray-400">Location:</span>
                {currentResult.alignment.location_match === true ? (
                  <span className="text-emerald-400 font-bold flex items-center space-x-1">
                    <Check className="h-3 w-3" /> <span>MATCH</span>
                  </span>
                ) : currentResult.alignment.location_match === false ? (
                  <span className="text-red-400 font-bold flex items-center space-x-1">
                    <X className="h-3 w-3" /> <span>CONFLICT</span>
                  </span>
                ) : (
                  <span className="text-gray-500">N/A</span>
                )}
              </div>

              <div className="flex items-center justify-between p-2 rounded bg-gray-950 border border-gray-800">
                <span className="text-gray-400">Polarity:</span>
                {currentResult.alignment.polarity_match ? (
                  <span className="text-emerald-400 font-bold flex items-center space-x-1">
                    <Check className="h-3 w-3" /> <span>CONSISTENT</span>
                  </span>
                ) : (
                  <span className="text-red-400 font-bold flex items-center space-x-1">
                    <X className="h-3 w-3" /> <span>CONFLICT</span>
                  </span>
                )}
              </div>
            </div>

            {/* Matched vs Mismatched List */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs pt-1">
              <div className="bg-gray-950/80 border border-gray-800 rounded-lg p-3 space-y-1.5">
                <div className="font-semibold text-emerald-400 flex items-center space-x-1 mb-1">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  <span>Matched Graph Triples ({currentResult.alignment.matched_components.length})</span>
                </div>
                {currentResult.alignment.matched_components.length > 0 ? (
                  <ul className="space-y-1 text-gray-300">
                    {currentResult.alignment.matched_components.map((m, i) => (
                      <li key={i} className="flex items-start space-x-1.5">
                        <span className="text-emerald-500 font-bold">•</span>
                        <span>{m}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <div className="text-gray-500 italic">No direct component matches identified.</div>
                )}
              </div>

              <div className="bg-gray-950/80 border border-gray-800 rounded-lg p-3 space-y-1.5">
                <div className="font-semibold text-red-400 flex items-center space-x-1 mb-1">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  <span>Unmatched / Conflicting Elements ({currentResult.alignment.mismatched_components.length})</span>
                </div>
                {currentResult.alignment.mismatched_components.length > 0 ? (
                  <ul className="space-y-1 text-gray-300">
                    {currentResult.alignment.mismatched_components.map((m, i) => (
                      <li key={i} className="flex items-start space-x-1.5">
                        <span className="text-red-500 font-bold">•</span>
                        <span>{m}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <div className="text-gray-500 italic">No component conflicts detected.</div>
                )}
              </div>
            </div>
          </div>

          {/* Dual Knowledge Graph Viewer Toggle */}
          <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 shadow-lg space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center space-x-2">
                <Layers className="h-4 w-4 text-blue-400" />
                <h3 className="text-sm font-semibold text-white">Interactive Graph Inspection</h3>
              </div>

              {/* Mode Switcher */}
              <div className="flex items-center p-1 bg-gray-950 border border-gray-800 rounded-lg">
                <button
                  onClick={() => setActiveGraphMode('claim')}
                  className={`px-3 py-1 text-xs font-medium rounded-md transition ${
                    activeGraphMode === 'claim'
                      ? 'bg-blue-600 text-white shadow'
                      : 'text-gray-400 hover:text-gray-200'
                  }`}
                >
                  Claim Graph (NetworkX)
                </button>
                <button
                  onClick={() => setActiveGraphMode('evidence')}
                  disabled={!currentResult.evidence_graph}
                  className={`px-3 py-1 text-xs font-medium rounded-md transition ${
                    activeGraphMode === 'evidence'
                      ? 'bg-emerald-600 text-white shadow'
                      : currentResult.evidence_graph
                      ? 'text-gray-400 hover:text-gray-200'
                      : 'text-gray-600 cursor-not-allowed'
                  }`}
                >
                  Evidence Graph {currentResult.evidence_graph ? '' : '(N/A)'}
                </button>
              </div>
            </div>

            {/* Graph Render Container */}
            <div className="border border-gray-800 rounded-lg overflow-hidden bg-[#0A0D14]">
              {activeGraphMode === 'claim' && currentResult.claim_graph && (
                <KnowledgeGraphViewer
                  graphs={[currentResult.claim_graph]}
                  claimTexts={{ [currentResult.claim_id]: currentResult.claim_text }}
                />
              )}

              {activeGraphMode === 'evidence' && currentResult.evidence_graph && (
                <KnowledgeGraphViewer
                  graphs={[currentResult.evidence_graph]}
                  claimTexts={{ [currentResult.evidence_graph.claim_id]: currentResult.top_evidence?.passage.text || "Retrieved Evidence" }}
                />
              )}

              {activeGraphMode === 'evidence' && !currentResult.evidence_graph && (
                <div className="h-80 flex items-center justify-center text-xs text-gray-500">
                  No evidence graph available for this claim.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
