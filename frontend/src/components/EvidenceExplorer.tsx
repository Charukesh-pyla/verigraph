import { useState } from 'react';
import { 
  Search, 
  ExternalLink, 
  BarChart3, 
  SlidersHorizontal, 
  HelpCircle,
  FileText,
  Key
} from 'lucide-react';

export interface EvidenceSource {
  title: string;
  url: string;
  snippet: string;
  raw_content?: string;
}

export interface EvidencePassage {
  id: string;
  text: string;
  source_url: string;
  source_title: string;
  word_count: number;
}

export interface RankedEvidencePassage {
  passage: EvidencePassage;
  tfidf_score: number;
  bm25_score: number;
  combined_score: number;
  rank: number;
}

export interface ClaimEvidenceResult {
  claim_id: string;
  claim_text: string;
  search_query: string;
  sources_count: number;
  sources: EvidenceSource[];
  passages_count: number;
  ranked_passages: RankedEvidencePassage[];
}

interface EvidenceExplorerProps {
  evidenceResults: ClaimEvidenceResult[];
  tavilyConfigured: boolean;
}

export default function EvidenceExplorer({
  evidenceResults,
  tavilyConfigured,
}: EvidenceExplorerProps) {
  const [selectedClaimIdx, setSelectedClaimIdx] = useState<number>(0);
  const [rankingMode, setRankingMode] = useState<'combined' | 'tfidf' | 'bm25'>('combined');

  if (!evidenceResults || evidenceResults.length === 0) {
    return (
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-12 text-center space-y-4">
        <div className="h-12 w-12 rounded-full bg-blue-600/10 text-blue-400 flex items-center justify-center mx-auto">
          <Search className="h-6 w-6" />
        </div>
        <h3 className="text-base font-semibold text-white">No Evidence Retrieved Yet</h3>
        <p className="text-xs text-gray-400 max-w-md mx-auto">
          Execute the verification pipeline from the "Claim Analysis" tab to automatically retrieve and rank web evidence.
        </p>
        {!tavilyConfigured && (
          <div className="mt-4 p-3 bg-amber-950/40 border border-amber-800/60 rounded-lg text-xs text-amber-300 max-w-lg mx-auto flex items-start space-x-2 text-left">
            <Key className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
            <div>
              <span className="font-semibold block">Tavily Search API Key Notice:</span>
              Add your free API key in <code className="bg-gray-950 px-1.5 py-0.5 rounded text-amber-200">backend/.env</code> as <code className="bg-gray-950 px-1.5 py-0.5 rounded text-amber-200">TAVILY_API_KEY=tvly-...</code> to enable live web retrieval.
            </div>
          </div>
        )}
      </div>
    );
  }

  const currentResult = evidenceResults[selectedClaimIdx] || evidenceResults[0];

  // Sort passages according to the selected ranking mode
  const sortedPassages = [...currentResult.ranked_passages].sort((a, b) => {
    if (rankingMode === 'tfidf') return b.tfidf_score - a.tfidf_score;
    if (rankingMode === 'bm25') return b.bm25_score - a.bm25_score;
    return b.combined_score - a.combined_score;
  });

  return (
    <div className="space-y-6">
      {/* Top Banner & Claim Selector */}
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <div className="h-9 w-9 rounded-lg bg-blue-600/20 border border-blue-500/30 flex items-center justify-center text-blue-400">
              <Search className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="text-sm font-semibold text-white">Evidence Retrieval & Dual Ranking</span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-blue-950 text-blue-400 border border-blue-800/60 font-semibold">
                  TF-IDF & BM25
                </span>
              </div>
              <p className="text-xs text-gray-400">External Web Sources & Probabilistic Passage Ranking</p>
            </div>
          </div>

          {/* Claim Selector Tabs */}
          {evidenceResults.length > 1 && (
            <div className="flex items-center space-x-1.5 bg-gray-950 border border-gray-800 p-1 rounded-lg">
              {evidenceResults.map((res, idx) => (
                <button
                  key={res.claim_id}
                  onClick={() => setSelectedClaimIdx(idx)}
                  className={`px-3 py-1 rounded text-xs font-mono font-medium transition-all ${
                    selectedClaimIdx === idx
                      ? 'bg-blue-600 text-white shadow-sm'
                      : 'text-gray-400 hover:text-gray-200 hover:bg-gray-800/60'
                  }`}
                >
                  {res.claim_id}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Claim Text and Generated Query Info */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 text-xs">
          <div className="bg-gray-950 border border-gray-800/80 p-3 rounded-lg space-y-1">
            <span className="text-gray-500 block font-medium">Claim Statement:</span>
            <span className="text-white font-medium">"{currentResult.claim_text}"</span>
          </div>

          <div className="bg-gray-950 border border-gray-800/80 p-3 rounded-lg space-y-1">
            <span className="text-gray-500 block font-medium">Automated Tavily Search Query:</span>
            <span className="text-cyan-400 font-mono font-medium">{currentResult.search_query}</span>
          </div>
        </div>
      </div>

      {/* Main Content: Sources & Ranked Passages */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Retrieved Web Sources (1 col) */}
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold text-white uppercase tracking-wider flex items-center space-x-2">
              <ExternalLink className="h-4 w-4 text-blue-400" />
              <span>Retrieved Sources ({currentResult.sources_count})</span>
            </h4>
          </div>

          {currentResult.sources.length === 0 ? (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 text-center space-y-2">
              <HelpCircle className="h-6 w-6 text-gray-500 mx-auto" />
              <p className="text-xs text-gray-400">No external web sources retrieved for this claim.</p>
              {!tavilyConfigured && (
                <p className="text-[11px] text-amber-400/80">Configure TAVILY_API_KEY in backend/.env to query live web sources.</p>
              )}
            </div>
          ) : (
            <div className="space-y-3">
              {currentResult.sources.map((src, i) => (
                <div key={i} className="bg-gray-900 border border-gray-800 hover:border-gray-700 p-4 rounded-xl space-y-2 transition-all">
                  <div className="flex items-start justify-between">
                    <a
                      href={src.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-xs font-semibold text-blue-400 hover:text-blue-300 line-clamp-1 flex items-center space-x-1"
                    >
                      <span>{src.title}</span>
                      <ExternalLink className="h-3 w-3 shrink-0" />
                    </a>
                  </div>
                  <p className="text-[11px] text-gray-400 line-clamp-2 leading-relaxed">
                    {src.snippet}
                  </p>
                  <div className="text-[10px] text-gray-500 font-mono truncate">
                    {src.url}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Right Column: Ranked Passages with Dual Scoring (2 cols) */}
        <div className="lg:col-span-2 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h4 className="text-xs font-semibold text-white uppercase tracking-wider flex items-center space-x-2">
              <FileText className="h-4 w-4 text-emerald-400" />
              <span>Ranked Evidence Passages ({sortedPassages.length})</span>
            </h4>

            {/* Ranking Mode Toggle Buttons */}
            <div className="flex items-center space-x-1 bg-gray-900 border border-gray-800 p-1 rounded-lg text-xs">
              <span className="text-gray-500 px-2 flex items-center space-x-1">
                <SlidersHorizontal className="h-3 w-3" />
                <span className="text-[11px]">Rank by:</span>
              </span>
              <button
                onClick={() => setRankingMode('combined')}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-all ${
                  rankingMode === 'combined'
                    ? 'bg-blue-600 text-white'
                    : 'text-gray-400 hover:text-white'
                }`}
              >
                Combined
              </button>
              <button
                onClick={() => setRankingMode('tfidf')}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-all ${
                  rankingMode === 'tfidf'
                    ? 'bg-indigo-600 text-white'
                    : 'text-gray-400 hover:text-white'
                }`}
              >
                TF-IDF
              </button>
              <button
                onClick={() => setRankingMode('bm25')}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-all ${
                  rankingMode === 'bm25'
                    ? 'bg-emerald-600 text-white'
                    : 'text-gray-400 hover:text-white'
                }`}
              >
                BM25
              </button>
            </div>
          </div>

          {sortedPassages.length === 0 ? (
            <div className="bg-gray-900 border border-gray-800 rounded-xl p-8 text-center space-y-2">
              <BarChart3 className="h-6 w-6 text-gray-500 mx-auto" />
              <p className="text-xs text-gray-400">No segmented passages available for ranking.</p>
            </div>
          ) : (
            <div className="space-y-3">
              {sortedPassages.map((item, idx) => (
                <div 
                  key={item.passage.id} 
                  className="bg-gray-900 border border-gray-800 hover:border-gray-700 p-4 rounded-xl space-y-3 transition-all"
                >
                  {/* Passage Header with Scores */}
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-gray-800 pb-2.5">
                    <div className="flex items-center space-x-2">
                      <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-blue-600/20 text-blue-400 border border-blue-500/30">
                        #{idx + 1}
                      </span>
                      <span className="text-xs text-gray-300 font-medium line-clamp-1 max-w-xs">
                        {item.passage.source_title}
                      </span>
                    </div>

                    {/* Dual Score Badges */}
                    <div className="flex items-center space-x-2 text-[11px] font-mono">
                      <span className="px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-800/60">
                        TF-IDF: <strong>{item.tfidf_score.toFixed(4)}</strong>
                      </span>
                      <span className="px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800/60">
                        BM25: <strong>{item.bm25_score.toFixed(4)}</strong>
                      </span>
                      <span className="px-2 py-0.5 rounded bg-gray-800 text-yellow-300 border border-gray-700">
                        Combined: <strong>{item.combined_score.toFixed(4)}</strong>
                      </span>
                    </div>
                  </div>

                  {/* Passage Text */}
                  <p className="text-xs text-gray-200 leading-relaxed font-sans">
                    "{item.passage.text}"
                  </p>

                  {/* Source Provenance Link */}
                  <div className="flex items-center justify-between text-[11px] text-gray-500 pt-1 border-t border-gray-800/60">
                    <a
                      href={item.passage.source_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-blue-400/80 hover:text-blue-300 underline flex items-center space-x-1"
                    >
                      <span className="truncate max-w-sm">{item.passage.source_url}</span>
                      <ExternalLink className="h-3 w-3 shrink-0" />
                    </a>
                    <span className="font-mono text-gray-500">{item.passage.word_count} words</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
