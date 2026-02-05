import React, { useState, useEffect } from 'react';
import { Search, FileText, Database, Download, Loader2, CheckCircle, AlertCircle, BarChart3, BookOpen, Sparkles, Zap, Brain } from 'lucide-react';

// API Configuration
const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

export default function RAGResearchSystem() {
  const [currentStep, setCurrentStep] = useState('initial');
  const [researchTopic, setResearchTopic] = useState('');
  const [query, setQuery] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [summary, setSummary] = useState('');
  const [csvData, setCsvData] = useState([]);
  const [csvHeaders, setCsvHeaders] = useState([]);
  const [storageInfo, setStorageInfo] = useState({ documents: 0, sizeMB: 0 });
  const [searchResults, setSearchResults] = useState([]);
  const [error, setError] = useState('');

  // Load storage info on component mount
  useEffect(() => {
    fetchStorageInfo();
  }, []);

  const fetchStorageInfo = async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/api/storage`);
      if (response.ok) {
        const data = await response.json();
        setStorageInfo({ documents: data.documents, sizeMB: data.sizeMB });
        if (data.documents > 0) {
          setCurrentStep('querying');
        }
      }
    } catch (error) {
      console.error('Failed to fetch storage info:', error);
    }
  };

  const startResearch = async () => {
    if (!researchTopic.trim()) return;

    setIsLoading(true);
    setCurrentStep('researching');
    setError('');

    try {
      const response = await fetch(`${API_BASE_URL}/api/research`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          topic: researchTopic
        }),
      });

      const data = await response.json();

      if (response.ok && data.success) {
        setStorageInfo({
          documents: data.documents,
          sizeMB: data.sizeMB
        });
        setCurrentStep('querying');
        setError('');
      } else {
        throw new Error(data.detail || 'Research failed');
      }
    } catch (error) {
      console.error('Research failed:', error);
      setError(`Research failed: ${error.message}`);
      setCurrentStep('initial');
    } finally {
      setIsLoading(false);
    }
  };

  const executeQuery = async () => {
    if (!query.trim()) return;

    setIsLoading(true);
    setError('');

    try {
      const response = await fetch(`${API_BASE_URL}/api/query`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          query: query,
          topic: researchTopic
        }),
      });

      const data = await response.json();

      if (response.ok && data.success) {
        setSummary(data.summary);
        setSearchResults(data.searchResults || []);
        setCsvHeaders(data.csvHeaders || []);
        setCsvData(data.csvData || []);
        setError('');
      } else {
        throw new Error(data.detail || 'Query failed');
      }
    } catch (error) {
      console.error('Query failed:', error);
      setError(`Query failed: ${error.message}`);
      setSummary('');
      setSearchResults([]);
      setCsvData([]);
      setCsvHeaders([]);
    } finally {
      setIsLoading(false);
    }
  };

  const downloadCSV = () => {
    if (!csvHeaders.length || !csvData.length) {
      alert('No CSV data available to download');
      return;
    }

    const csvContent = [csvHeaders.join(','), ...csvData.map(row => row.join(','))].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `research_data_${Date.now()}.csv`;
    a.click();
    window.URL.revokeObjectURL(url);
  };

  const downloadSummary = () => {
    if (!summary) {
      alert('No summary available to download');
      return;
    }

    const content = `Research Query: ${query}\n\n${'='.repeat(60)}\n\nSUMMARY:\n\n${summary}\n\n${'='.repeat(60)}\nGenerated: ${new Date().toLocaleString()}`;
    const blob = new Blob([content], { type: 'text/plain' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `research_summary_${Date.now()}.txt`;
    a.click();
    window.URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-white p-4 md:p-8 relative overflow-hidden">
      {/* Animated background elements */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute top-20 left-10 w-72 h-72 bg-purple-600/10 rounded-full blur-3xl animate-pulse" />
        <div className="absolute bottom-20 right-20 w-96 h-96 bg-pink-600/10 rounded-full blur-3xl animate-pulse" style={{ animationDelay: '1s' }} />
        <div className="absolute top-1/2 left-1/3 w-64 h-64 bg-blue-600/10 rounded-full blur-3xl animate-pulse" style={{ animationDelay: '2s' }} />
      </div>

      <div className="max-w-7xl mx-auto relative z-10">

        {/* Header */}
        <div className="mb-12">
          <div className="inline-flex items-center gap-3 bg-gradient-to-r from-purple-500/20 to-pink-500/20 border border-purple-500/30 rounded-full px-6 py-3 mb-4">
            <Brain className="w-6 h-6 text-purple-400" />
            <span className="text-sm font-medium text-purple-300">AI Research Assistant</span>
            <Sparkles className="w-4 h-4 text-pink-400" />
          </div>
          <h1 className="text-5xl md:text-7xl font-black mb-3 tracking-tight">
            <span className="text-white">Research.</span>
            <br />
            <span className="text-transparent bg-clip-text bg-gradient-to-r from-purple-400 via-pink-400 to-orange-400">
              Analyze. Extract.
            </span>
          </h1>
          <p className="text-xl text-slate-400 max-w-2xl">
            Scrape the web, vectorize knowledge, get answers with structured data
          </p>
        </div>

        {/* Connection Status */}
        <div className="mb-6">
          <div className="inline-flex items-center gap-2 px-4 py-2 bg-slate-900 border border-slate-700 rounded-lg">
            <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />
            <span className="text-sm text-slate-400">Connected to API: {API_BASE_URL}</span>
          </div>
        </div>

        {/* Error Display */}
        {error && (
          <div className="mb-6 p-4 bg-red-900/20 border border-red-500/50 rounded-lg flex items-center gap-3">
            <AlertCircle className="w-5 h-5 text-red-400" />
            <span className="text-red-300">{error}</span>
            <button
              onClick={() => setError('')}
              className="ml-auto text-red-400 hover:text-red-300"
            >
              ×
            </button>
          </div>
        )}

        {/* Status Tracker */}
        {storageInfo.documents > 0 && (
          <div className="mb-8 flex items-center gap-4 flex-wrap">
            <div className="bg-slate-900 border-2 border-purple-500/50 rounded-2xl px-5 py-3 transform hover:scale-105 transition-transform">
              <div className="text-3xl font-black text-purple-400">{storageInfo.documents}</div>
              <div className="text-xs text-slate-500 uppercase tracking-wider">Documents</div>
            </div>
            <div className="bg-slate-900 border-2 border-pink-500/50 rounded-2xl px-5 py-3 transform hover:scale-105 transition-transform">
              <div className="text-3xl font-black text-pink-400">{storageInfo.sizeMB}</div>
              <div className="text-xs text-slate-500 uppercase tracking-wider">Megabytes</div>
            </div>
            <div className="flex-1 min-w-[200px]">
              <div className="flex items-center gap-2">
                {['initial', 'researching', 'querying'].map((step, idx) => (
                  <React.Fragment key={step}>
                    <div className={`w-3 h-3 rounded-full transition-all ${
                      currentStep === step ? 'bg-purple-500 ring-4 ring-purple-500/30' :
                      ['researching', 'querying'].indexOf(currentStep) > idx ? 'bg-green-500' : 'bg-slate-700'
                    }`} />
                    {idx < 2 && <div className="flex-1 h-0.5 bg-slate-800" />}
                  </React.Fragment>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Initial Research */}
        {currentStep === 'initial' && (
          <div className="bg-gradient-to-br from-slate-900 to-slate-800 border-2 border-slate-700 rounded-3xl p-8 md:p-12 mb-8 shadow-2xl">
            <div className="max-w-3xl mx-auto">
              <div className="flex items-center gap-3 mb-6">
                <div className="bg-purple-500/20 p-3 rounded-xl">
                  <Zap className="w-8 h-8 text-purple-400" />
                </div>
                <div>
                  <h2 className="text-3xl font-bold">What are we researching?</h2>
                  <p className="text-slate-400 mt-1">Give me a topic and I'll hunt down the data</p>
                </div>
              </div>

              <div className="space-y-4">
                <input
                  type="text"
                  value={researchTopic}
                  onChange={(e) => setResearchTopic(e.target.value)}
                  onKeyPress={(e) => e.key === 'Enter' && startResearch()}
                  placeholder="Try: renewable energy trends, AI market analysis, climate tech funding..."
                  className="w-full bg-slate-950 border-2 border-slate-700 focus:border-purple-500 rounded-xl px-6 py-5 text-lg text-white placeholder-slate-600 focus:outline-none transition-colors"
                  disabled={isLoading}
                />

                <button
                  onClick={startResearch}
                  disabled={isLoading || !researchTopic.trim()}
                  className="w-full bg-gradient-to-r from-purple-600 to-pink-600 hover:from-purple-500 hover:to-pink-500 disabled:from-slate-800 disabled:to-slate-800 disabled:cursor-not-allowed text-white font-bold py-5 rounded-xl transition-all transform hover:scale-[1.02] active:scale-[0.98] flex items-center justify-center gap-3 text-lg shadow-lg"
                >
                  {isLoading ? (
                    <>
                      <Loader2 className="w-6 h-6 animate-spin" />
                      Unleashing the web scrapers...
                    </>
                  ) : (
                    <>
                      <Sparkles className="w-6 h-6" />
                      Start Research
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Researching Animation */}
        {currentStep === 'researching' && isLoading && (
          <div className="bg-slate-900 border-2 border-purple-500/50 rounded-3xl p-12 mb-8 text-center">
            <div className="inline-block relative mb-6">
              <div className="w-24 h-24 border-4 border-purple-500/30 border-t-purple-500 rounded-full animate-spin" />
              <Database className="w-10 h-10 text-purple-400 absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2" />
            </div>
            <h2 className="text-2xl font-bold mb-3">Researching: <span className="text-purple-400">{researchTopic}</span></h2>
            <div className="max-w-md mx-auto space-y-2 text-left">
              <div className="flex items-center gap-3 text-slate-400">
                <div className="w-2 h-2 bg-purple-500 rounded-full animate-ping" />
                <span>Discovering URLs and PDFs...</span>
              </div>
              <div className="flex items-center gap-3 text-slate-400">
                <div className="w-2 h-2 bg-pink-500 rounded-full animate-ping" style={{ animationDelay: '0.2s' }} />
                <span>Extracting content with Firecrawl...</span>
              </div>
              <div className="flex items-center gap-3 text-slate-400">
                <div className="w-2 h-2 bg-blue-500 rounded-full animate-ping" style={{ animationDelay: '0.4s' }} />
                <span>Vectorizing with OpenAI embeddings...</span>
              </div>
            </div>
          </div>
        )}

        {/* Query Interface */}
        {currentStep === 'querying' && (
          <>
            <div className="grid md:grid-cols-3 gap-6 mb-8">
              <div className="md:col-span-2 bg-slate-900 border-2 border-slate-700 rounded-3xl p-6">
                <div className="flex items-start gap-4 mb-4">
                  <div className="bg-pink-500/20 p-2 rounded-lg mt-1">
                    <Search className="w-5 h-5 text-pink-400" />
                  </div>
                  <div className="flex-1">
                    <label className="block text-sm font-bold text-slate-400 mb-2">
                      RESEARCHING → <span className="text-pink-400">{researchTopic || 'Ready for queries'}</span>
                    </label>
                    <input
                      type="text"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      onKeyPress={(e) => e.key === 'Enter' && executeQuery()}
                      placeholder="Ask me anything about your research..."
                      className="w-full bg-slate-950 border border-slate-700 focus:border-pink-500 rounded-lg px-4 py-3 text-white placeholder-slate-600 focus:outline-none transition-colors"
                      disabled={isLoading}
                    />
                  </div>
                </div>

                <button
                  onClick={executeQuery}
                  disabled={isLoading || !query.trim()}
                  className="w-full bg-pink-600 hover:bg-pink-500 disabled:bg-slate-800 disabled:cursor-not-allowed text-white font-bold py-3 rounded-lg transition-all transform hover:scale-[1.01] active:scale-[0.99] flex items-center justify-center gap-2"
                >
                  {isLoading ? (
                    <>
                      <Loader2 className="w-5 h-5 animate-spin" />
                      Thinking...
                    </>
                  ) : (
                    <>
                      <Zap className="w-5 h-5" />
                      Get Answer
                    </>
                  )}
                </button>
              </div>

              <div className="bg-gradient-to-br from-purple-900/30 to-pink-900/30 border-2 border-purple-500/30 rounded-3xl p-6">
                <h3 className="text-sm font-bold text-purple-300 mb-4 uppercase tracking-wider">Quick Stats</h3>
                <div className="space-y-3">
                  <div>
                    <div className="text-2xl font-black text-white">{searchResults.length || '—'}</div>
                    <div className="text-xs text-slate-400">Sources Retrieved</div>
                  </div>
                  <div>
                    <div className="text-2xl font-black text-white">{csvData.length || '—'}</div>
                    <div className="text-xs text-slate-400">Data Rows</div>
                  </div>
                  <div>
                    <div className="text-2xl font-black text-white">{summary ? '✓' : '—'}</div>
                    <div className="text-xs text-slate-400">Summary Ready</div>
                  </div>
                </div>
              </div>
            </div>

            {/* Search Results */}
            {searchResults.length > 0 && (
              <div className="mb-8">
                <h3 className="text-xl font-bold mb-4 flex items-center gap-2">
                  <div className="w-1 h-6 bg-purple-500 rounded-full" />
                  Retrieved Sources
                </h3>
                <div className="grid md:grid-cols-3 gap-4">
                  {searchResults.map((result, idx) => (
                    <div key={idx} className="bg-slate-900 border border-slate-700 hover:border-purple-500/50 rounded-2xl p-5 transition-all group">
                      <div className="flex items-center justify-between mb-3">
                        <span className="text-xs font-black text-purple-400">#{idx + 1}</span>
                        <div className="flex items-center gap-1">
                          <div className="w-1.5 h-1.5 bg-green-500 rounded-full" />
                          <span className="text-xs text-slate-500">{result.similarity.toFixed(3)}</span>
                        </div>
                      </div>
                      <p className="text-sm text-slate-300 line-clamp-4 group-hover:line-clamp-none transition-all">{result.text}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Summary */}
            {summary && (
              <div className="mb-8 bg-gradient-to-br from-slate-900 via-purple-900/20 to-slate-900 border-2 border-purple-500/30 rounded-3xl p-8">
                <div className="flex items-start justify-between mb-6">
                  <div className="flex items-center gap-3">
                    <div className="bg-purple-500/20 p-2 rounded-lg">
                      <FileText className="w-6 h-6 text-purple-400" />
                    </div>
                    <div>
                      <h3 className="text-2xl font-bold">Summary</h3>
                      <p className="text-sm text-slate-400">AI-generated insights</p>
                    </div>
                  </div>
                  <button
                    onClick={downloadSummary}
                    className="flex items-center gap-2 px-4 py-2 bg-purple-600 hover:bg-purple-500 rounded-lg transition-colors"
                  >
                    <Download className="w-4 h-4" />
                    Save
                  </button>
                </div>
                <div className="bg-slate-950/50 border border-slate-800 rounded-xl p-6">
                  <p className="text-slate-300 leading-relaxed text-lg">{summary}</p>
                </div>
              </div>
            )}

            {/* CSV Data */}
            {csvData.length > 0 && (
              <div className="bg-slate-900 border-2 border-slate-700 rounded-3xl overflow-hidden">
                <div className="p-6 border-b border-slate-700 flex items-center justify-between">
                  <div className="flex items-center gap-3">
                    <div className="bg-pink-500/20 p-2 rounded-lg">
                      <BarChart3 className="w-6 h-6 text-pink-400" />
                    </div>
                    <div>
                      <h3 className="text-2xl font-bold">Data Extract</h3>
                      <p className="text-sm text-slate-400">{csvData.length} rows × {csvHeaders.length} columns</p>
                    </div>
                  </div>
                  <button
                    onClick={downloadCSV}
                    className="flex items-center gap-2 px-4 py-2 bg-pink-600 hover:bg-pink-500 rounded-lg transition-colors"
                  >
                    <Download className="w-4 h-4" />
                    CSV
                  </button>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full">
                    <thead>
                      <tr className="border-b border-slate-700 bg-slate-950">
                        {csvHeaders.map((header, idx) => (
                          <th key={idx} className="px-6 py-4 text-left text-sm font-bold text-pink-400 uppercase tracking-wider">
                            {header}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {csvData.slice(0, 10).map((row, rowIdx) => (
                        <tr key={rowIdx} className="border-b border-slate-800 hover:bg-slate-800/50 transition-colors">
                          {row.map((cell, cellIdx) => (
                            <td key={cellIdx} className="px-6 py-4 text-slate-300">
                              {cell}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {csvData.length > 10 && (
                    <div className="p-4 text-center text-slate-400 text-sm">
                      Showing first 10 rows of {csvData.length} total rows
                    </div>
                  )}
                </div>
              </div>
            )}
          </>
        )}

        {/* Footer */}
        <div className="mt-16 text-center">
          <div className="inline-flex items-center gap-2 text-sm text-slate-600">
            <span>Powered by</span>
            <span className="text-purple-400 font-semibold">OpenAI</span>
            <span>×</span>
            <span className="text-pink-400 font-semibold">ChromaDB</span>
            <span>×</span>
            <span className="text-blue-400 font-semibold">Firecrawl</span>
            <span>×</span>
            <span className="text-green-400 font-semibold">FastAPI</span>
          </div>
        </div>
      </div>
    </div>
  );
}