import { useState } from 'react';
import ReactFlow, { 
  Background, 
  Controls, 
  MiniMap, 
  Node, 
  Edge,
  BackgroundVariant 
} from 'reactflow';
import 'reactflow/dist/style.css';
import { Network, Info, Layers } from 'lucide-react';

export interface KnowledgeGraphData {
  claim_id: string;
  graph_type: string;
  nodes: Array<{
    id: string;
    label: string;
    node_type: string;
    sub_type?: string;
    properties: Record<string, any>;
  }>;
  edges: Array<{
    id: string;
    source: string;
    target: string;
    relation: string;
    properties: Record<string, any>;
  }>;
  react_flow: {
    nodes: Node[];
    edges: Edge[];
  };
  summary: {
    total_nodes: number;
    total_edges: number;
    event_nodes: number;
    entity_nodes: number;
    attribute_nodes: number;
  };
}

interface KnowledgeGraphViewerProps {
  graphs: KnowledgeGraphData[];
  claimTexts?: Record<string, string>;
}

export default function KnowledgeGraphViewer({ graphs, claimTexts }: KnowledgeGraphViewerProps) {
  const [selectedClaimIdx, setSelectedClaimIdx] = useState<number>(0);
  const [selectedNode, setSelectedNode] = useState<any | null>(null);

  if (!graphs || graphs.length === 0) {
    return (
      <div className="bg-gray-900 border border-gray-800 rounded-xl p-12 text-center space-y-4">
        <div className="h-12 w-12 rounded-full bg-blue-600/10 text-blue-400 flex items-center justify-center mx-auto">
          <Network className="h-6 w-6" />
        </div>
        <h3 className="text-base font-semibold text-white">No Knowledge Graph Available Yet</h3>
        <p className="text-xs text-gray-400 max-w-md mx-auto">
          Execute the Claim Analysis on the "Claim Analysis" tab to construct and visualize semantic Knowledge Graphs.
        </p>
      </div>
    );
  }

  const currentGraph = graphs[selectedClaimIdx] || graphs[0];
  const claimText = claimTexts?.[currentGraph.claim_id] || "";

  const onNodeClick = (_: any, node: Node) => {
    setSelectedNode(node);
  };

  return (
    <div className="space-y-4">
      {/* Top Selector & Stats Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 bg-gray-900 border border-gray-800 rounded-xl p-4">
        <div className="flex items-center space-x-3">
          <div className="h-8 w-8 rounded-lg bg-indigo-600/20 border border-indigo-500/30 flex items-center justify-center text-indigo-400">
            <Network className="h-4 w-4" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-sm font-semibold text-white">Semantic Knowledge Graph</span>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-indigo-950 text-indigo-400 border border-indigo-800/60 font-semibold">
                NetworkX
              </span>
            </div>
            <p className="text-xs text-gray-400">Visualizing Directed Semantic Predicate-Argument Structures</p>
          </div>
        </div>

        {/* Claim Selector Pills */}
        {graphs.length > 1 && (
          <div className="flex items-center space-x-1.5 bg-gray-950 border border-gray-800 p-1 rounded-lg">
            {graphs.map((g, idx) => (
              <button
                key={g.claim_id}
                onClick={() => {
                  setSelectedClaimIdx(idx);
                  setSelectedNode(null);
                }}
                className={`px-3 py-1 rounded text-xs font-mono font-medium transition-all ${
                  selectedClaimIdx === idx
                    ? 'bg-blue-600 text-white shadow-sm'
                    : 'text-gray-400 hover:text-gray-200 hover:bg-gray-800/60'
                }`}
              >
                {g.claim_id}
              </button>
            ))}
          </div>
        )}

        {/* Graph Summary Badges */}
        <div className="flex items-center space-x-2 text-xs">
          <span className="px-2.5 py-1 rounded-lg bg-gray-800 text-gray-300 border border-gray-700/60">
            Nodes: <strong className="text-white font-mono">{currentGraph.summary.total_nodes}</strong>
          </span>
          <span className="px-2.5 py-1 rounded-lg bg-gray-800 text-gray-300 border border-gray-700/60">
            Edges: <strong className="text-white font-mono">{currentGraph.summary.total_edges}</strong>
          </span>
          <span className="px-2.5 py-1 rounded-lg bg-indigo-950 text-indigo-300 border border-indigo-800/60">
            Events: <strong className="font-mono">{currentGraph.summary.event_nodes}</strong>
          </span>
          <span className="px-2.5 py-1 rounded-lg bg-blue-950 text-blue-300 border border-blue-800/60">
            Entities: <strong className="font-mono">{currentGraph.summary.entity_nodes}</strong>
          </span>
          <span className="px-2.5 py-1 rounded-lg bg-amber-950 text-amber-300 border border-amber-800/60">
            Attributes: <strong className="font-mono">{currentGraph.summary.attribute_nodes}</strong>
          </span>
        </div>
      </div>

      {/* Claim Banner */}
      {claimText && (
        <div className="bg-gray-900/60 border border-gray-800 rounded-lg px-4 py-2 text-xs text-gray-300 flex items-center space-x-2">
          <span className="font-semibold text-blue-400 font-mono">{currentGraph.claim_id}:</span>
          <span className="italic">"{claimText}"</span>
        </div>
      )}

      {/* Main Graph Canvas and Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        {/* React Flow Canvas (3 cols) */}
        <div className="lg:col-span-3 bg-gray-950 border border-gray-800 rounded-xl overflow-hidden h-[480px] relative shadow-inner">
          <ReactFlow
            nodes={currentGraph.react_flow.nodes}
            edges={currentGraph.react_flow.edges}
            onNodeClick={onNodeClick}
            fitView
            attributionPosition="bottom-right"
          >
            <Background color="#1F2937" gap={16} variant={BackgroundVariant.Dots} />
            <Controls className="react-flow__controls" />
            <MiniMap 
              nodeColor={(node: any) => {
                if (node.data?.node_type === 'EVENT') return '#6366F1';
                if (node.data?.node_type === 'ENTITY') return '#2563EB';
                return '#D97706';
              }}
              style={{ backgroundColor: '#111827', border: '1px solid #1F2937', borderRadius: '8px' }}
              maskColor="rgba(17, 24, 39, 0.7)"
            />
          </ReactFlow>

          {/* Graph Legend Overlay */}
          <div className="absolute top-3 left-3 bg-gray-900/90 backdrop-blur border border-gray-800 rounded-lg p-2.5 text-[11px] space-y-1.5 shadow-md z-10">
            <div className="text-gray-400 font-medium uppercase text-[10px] tracking-wider mb-1">Legend</div>
            <div className="flex items-center space-x-2">
              <span className="h-2.5 w-2.5 rounded-full bg-[#6366F1]" />
              <span className="text-indigo-200">Event Node (Trigger / Frame)</span>
            </div>
            <div className="flex items-center space-x-2">
              <span className="h-2.5 w-2.5 rounded-full bg-[#2563EB]" />
              <span className="text-blue-200">Entity Node (ARG0 / ARG1 / ARG2)</span>
            </div>
            <div className="flex items-center space-x-2">
              <span className="h-2.5 w-2.5 rounded-full bg-[#D97706]" />
              <span className="text-amber-200">Attribute Node (Time / Loc)</span>
            </div>
          </div>
        </div>

        {/* Node Inspector Panel (1 col) */}
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center space-x-2 border-b border-gray-800 pb-2 mb-3">
              <Info className="h-4 w-4 text-blue-400" />
              <h4 className="text-xs font-semibold text-white uppercase tracking-wider">Node Inspector</h4>
            </div>

            {selectedNode ? (
              <div className="space-y-3 text-xs">
                <div>
                  <span className="text-gray-500 block mb-0.5">Node ID</span>
                  <span className="text-white font-mono bg-gray-950 px-2 py-1 rounded border border-gray-800 block break-all">
                    {selectedNode.id}
                  </span>
                </div>

                <div>
                  <span className="text-gray-500 block mb-0.5">Label</span>
                  <span className="text-white font-semibold">
                    {selectedNode.data?.label}
                  </span>
                </div>

                <div>
                  <span className="text-gray-500 block mb-0.5">Category</span>
                  <span className={`inline-block px-2 py-0.5 rounded text-[11px] font-mono font-medium ${
                    selectedNode.data?.node_type === 'EVENT'
                      ? 'bg-indigo-950 text-indigo-300 border border-indigo-800/60'
                      : selectedNode.data?.node_type === 'ENTITY'
                      ? 'bg-blue-950 text-blue-300 border border-blue-800/60'
                      : 'bg-amber-950 text-amber-300 border border-amber-800/60'
                  }`}>
                    {selectedNode.data?.node_type} ({selectedNode.data?.sub_type || 'generic'})
                  </span>
                </div>

                {selectedNode.data?.properties && (
                  <div className="pt-2 border-t border-gray-800">
                    <span className="text-gray-500 block mb-1">Properties</span>
                    <pre className="bg-gray-950 p-2 rounded border border-gray-800 font-mono text-[10px] text-gray-300 overflow-x-auto max-h-36">
                      {JSON.stringify(selectedNode.data.properties, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            ) : (
              <div className="text-center py-10 space-y-2">
                <Layers className="h-8 w-8 text-gray-600 mx-auto" />
                <p className="text-xs text-gray-400">Click any node on the graph to inspect its semantic properties.</p>
              </div>
            )}
          </div>

          <div className="pt-3 border-t border-gray-800 text-[11px] text-gray-500">
            <span>Powered by NetworkX & React Flow</span>
          </div>
        </div>
      </div>
    </div>
  );
}
