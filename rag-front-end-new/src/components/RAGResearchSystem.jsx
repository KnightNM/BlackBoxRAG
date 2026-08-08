import React, { useState, useEffect } from 'react';
import { Search, FileText, Database, Download, Loader2, AlertCircle, BarChart3, Sparkles, Zap, Brain } from 'lucide-react';
import styles from './RAGResearchSystem.module.css';

// API Configuration
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const REQUEST_TIMEOUT_MS = 10 * 60 * 1000;

const fetchJson = async (path, options = {}) => {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(`${API_BASE_URL}${path}`, { ...options, signal: controller.signal });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail || `Request failed with status ${response.status}`);
    }
    return data;
  } finally {
    window.clearTimeout(timeout);
  }
};

const escapeCsvCell = (value) => {
  let text = String(value ?? '');
  if (/^[=+\-@]/.test(text)) text = `'${text}`;
  return `"${text.replaceAll('"', '""')}"`;
};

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
  const [connectionStatus, setConnectionStatus] = useState('checking');

  useEffect(() => {
    fetchStorageInfo();
  }, []);

  const fetchStorageInfo = async () => {
    try {
      const data = await fetchJson('/api/storage');
      setStorageInfo({ documents: data.documents, sizeMB: data.sizeMB });
      setConnectionStatus('online');
    } catch (error) {
      console.error('Failed to fetch storage info:', error);
      setConnectionStatus('offline');
      setError(`API unavailable: ${error.message}`);
    }
  };

  const startResearch = async () => {
    if (!researchTopic.trim()) return;

    setIsLoading(true);
    setCurrentStep('researching');
    setError('');

    try {
      const data = await fetchJson('/api/research', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic: researchTopic }),
      });
      if (data.success) {
        setStorageInfo({ documents: data.documents, sizeMB: data.sizeMB });
        setCurrentStep('querying');
        setError('');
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
      const data = await fetchJson('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: query, topic: researchTopic }),
      });
      if (data.success) {
        setSummary(data.summary);
        setSearchResults(data.searchResults || []);
        setCsvHeaders(data.csvHeaders || []);
        setCsvData(data.csvData || []);
        setError('');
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
      setError('No CSV data is available to download yet.');
      return;
    }

    const csvContent = [
      csvHeaders.map(escapeCsvCell).join(','),
      ...csvData.map(row => row.map(escapeCsvCell).join(',')),
    ].join('\r\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `research_data_${Date.now()}.csv`;
    a.click();
    window.URL.revokeObjectURL(url);
  };

  const downloadSummary = () => {
    if (!summary) {
      setError('No summary is available to download yet.');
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
    <div className={styles.container}>
      <div className={styles.background}>
        <div className={`${styles.bgBlob} ${styles.bgBlob1}`} />
        <div className={`${styles.bgBlob} ${styles.bgBlob2}`} />
        <div className={`${styles.bgBlob} ${styles.bgBlob3}`} />
      </div>

      <div className={styles.content}>
        {/* Header */}
        <div className={styles.header}>
          <div className={styles.badge}>
            <Brain className={styles.badgeIcon} />
            <span>AI Research Assistant</span>
            <Sparkles className={styles.badgeIconSmall} />
          </div>
          <h1 className={styles.title}>
            <span className={styles.titleWhite}>Research.</span>
            <br />
            <span className={styles.titleGradient}>Analyze. Extract.</span>
          </h1>
          <p className={styles.subtitle}>
            Scrape the web, vectorize knowledge, get answers with structured data
          </p>
        </div>

        {/* Connection Status */}
        <div aria-live="polite" className={`${styles.statusBadge} ${connectionStatus === 'offline' ? styles.statusBadgeOffline : ''}`}>
          <div className={`${styles.statusDot} ${connectionStatus === 'offline' ? styles.statusDotOffline : ''}`} />
          <span>{connectionStatus === 'online' ? 'Connected' : connectionStatus === 'offline' ? 'Offline' : 'Checking'}: {API_BASE_URL}</span>
        </div>

        {/* Error Display */}
        {error && (
          <div className={styles.errorBox} role="alert">
            <AlertCircle className={styles.errorIcon} />
            <span>{error}</span>
            <button aria-label="Dismiss error" onClick={() => setError('')} className={styles.errorClose}>×</button>
          </div>
        )}

        {/* Status Tracker */}
        {storageInfo.documents > 0 && (
          <div className={styles.statsContainer}>
            <div className={styles.statCard}>
              <div className={styles.statNumber}>{storageInfo.documents}</div>
              <div className={styles.statLabel}>Documents</div>
            </div>
            <div className={`${styles.statCard} ${styles.statCardPink}`}>
              <div className={styles.statNumber}>{storageInfo.sizeMB}</div>
              <div className={styles.statLabel}>Megabytes</div>
            </div>
            <div className={styles.progressContainer}>
              <div className={styles.progressTrack}>
                {['initial', 'researching', 'querying'].map((step, idx) => (
                  <React.Fragment key={step}>
                    <div className={`${styles.progressDot} ${
                      currentStep === step ? styles.progressDotActive :
                      ['researching', 'querying'].indexOf(currentStep) > idx ? styles.progressDotComplete : ''
                    }`} />
                    {idx < 2 && <div className={styles.progressLine} />}
                  </React.Fragment>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Initial Research */}
        {currentStep === 'initial' && (
          <div className={styles.researchCard}>
            <div className={styles.researchCardInner}>
              <div className={styles.researchHeader}>
                <div className={styles.iconBox}>
                  <Zap className={styles.icon} />
                </div>
                <div>
                  <h2 className={styles.cardTitle}>What are we researching?</h2>
                  <p className={styles.cardSubtitle}>Give me a topic and I'll hunt down the data</p>
                </div>
              </div>

              <div className={styles.inputGroup}>
                <input
                  type="text"
                  aria-label="Research topic"
                  value={researchTopic}
                  onChange={(e) => setResearchTopic(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && startResearch()}
                  placeholder="Try: renewable energy trends, AI market analysis, climate tech funding..."
                  className={styles.input}
                  disabled={isLoading}
                />

                <button
                  onClick={startResearch}
                  disabled={isLoading || !researchTopic.trim()}
                  className={`${styles.button} ${styles.buttonPrimary}`}
                >
                  {isLoading ? (
                    <>
                      <Loader2 className={styles.spinIcon} />
                      Unleashing the web scrapers...
                    </>
                  ) : (
                    <>
                      <Sparkles className={styles.buttonIcon} />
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
          <div className={styles.loadingCard}>
            <div className={styles.spinner}>
              <div className={styles.spinnerRing} />
              <Database className={styles.spinnerIcon} />
            </div>
            <h2 className={styles.loadingTitle}>
              Researching: <span className={styles.highlight}>{researchTopic}</span>
            </h2>
            <div className={styles.loadingSteps}>
              <div className={styles.loadingStep}>
                <div className={`${styles.loadingDot} ${styles.loadingDot1}`} />
                <span>Discovering URLs and PDFs...</span>
              </div>
              <div className={styles.loadingStep}>
                <div className={`${styles.loadingDot} ${styles.loadingDot2}`} />
                <span>Extracting content with Firecrawl...</span>
              </div>
              <div className={styles.loadingStep}>
                <div className={`${styles.loadingDot} ${styles.loadingDot3}`} />
                <span>Vectorizing with OpenAI embeddings...</span>
              </div>
            </div>
          </div>
        )}

        {/* Query Interface */}
        {currentStep === 'querying' && (
          <>
            <div className={styles.queryGrid}>
              <div className={styles.queryCard}>
                <div className={styles.queryInputSection}>
                  <div className={styles.iconBoxSmall}>
                    <Search className={styles.iconSmall} />
                  </div>
                  <div className={styles.queryInputWrapper}>
                    <label className={styles.queryLabel}>
                      RESEARCHING → <span className={styles.highlightPink}>{researchTopic || 'Ready for queries'}</span>
                    </label>
                    <input
                      type="text"
                      aria-label="Research question"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      onKeyDown={(e) => e.key === 'Enter' && executeQuery()}
                      placeholder="Ask me anything about your research..."
                      className={styles.queryInput}
                      disabled={isLoading}
                    />
                  </div>
                </div>

                <button
                  onClick={executeQuery}
                  disabled={isLoading || !query.trim()}
                  className={`${styles.button} ${styles.buttonQuery}`}
                >
                  {isLoading ? (
                    <>
                      <Loader2 className={styles.spinIcon} />
                      Thinking...
                    </>
                  ) : (
                    <>
                      <Zap className={styles.buttonIcon} />
                      Get Answer
                    </>
                  )}
                </button>
              </div>

              <div className={styles.statsCard}>
                <h3 className={styles.statsTitle}>Quick Stats</h3>
                <div className={styles.statsGrid}>
                  <div className={styles.statItem}>
                    <div className={styles.statValue}>{searchResults.length || '—'}</div>
                    <div className={styles.statText}>Sources Retrieved</div>
                  </div>
                  <div className={styles.statItem}>
                    <div className={styles.statValue}>{csvData.length || '—'}</div>
                    <div className={styles.statText}>Data Rows</div>
                  </div>
                  <div className={styles.statItem}>
                    <div className={styles.statValue}>{summary ? '✓' : '—'}</div>
                    <div className={styles.statText}>Summary Ready</div>
                  </div>
                </div>
              </div>
            </div>

            {/* Search Results */}
            {searchResults.length > 0 && (
              <div className={styles.section}>
                <h3 className={styles.sectionTitle}>
                  <div className={styles.sectionTitleBar} />
                  Retrieved Sources
                </h3>
                <div className={styles.resultsGrid}>
                  {searchResults.map((result, idx) => (
                    <div key={idx} className={styles.resultCard}>
                      <div className={styles.resultHeader}>
                        <span className={styles.resultNumber}>#{idx + 1}</span>
                        <div className={styles.resultScore}>
                          <div className={styles.scoreDot} />
                          <span>Distance {result.distance.toFixed(3)}</span>
                        </div>
                      </div>
                      <p className={styles.resultText}>{result.text}</p>
                      {result.sourceUrl && (
                        <a href={result.sourceUrl} target="_blank" rel="noreferrer" className={styles.resultSource}>
                          View source
                        </a>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Summary */}
            {summary && (
              <div className={styles.summaryCard}>
                <div className={styles.summaryHeader}>
                  <div className={styles.summaryTitleSection}>
                    <div className={styles.iconBoxSmall}>
                      <FileText className={styles.icon} />
                    </div>
                    <div>
                      <h3 className={styles.summaryTitle}>Summary</h3>
                      <p className={styles.summarySubtitle}>AI-generated insights</p>
                    </div>
                  </div>
                  <button onClick={downloadSummary} className={styles.downloadButton}>
                    <Download className={styles.buttonIcon} />
                    Save
                  </button>
                </div>
                <div className={styles.summaryContent}>
                  <p>{summary}</p>
                </div>
              </div>
            )}

            {/* CSV Data */}
            {csvData.length > 0 && (
              <div className={styles.tableCard}>
                <div className={styles.tableHeader}>
                  <div className={styles.tableTitleSection}>
                    <div className={styles.iconBoxSmall}>
                      <BarChart3 className={styles.icon} />
                    </div>
                    <div>
                      <h3 className={styles.tableTitle}>Data Extract</h3>
                      <p className={styles.tableSubtitle}>{csvData.length} rows × {csvHeaders.length} columns</p>
                    </div>
                  </div>
                  <button onClick={downloadCSV} className={styles.downloadButtonPink}>
                    <Download className={styles.buttonIcon} />
                    CSV
                  </button>
                </div>

                <div className={styles.tableWrapper}>
                  <table className={styles.table}>
                    <thead>
                      <tr>
                        {csvHeaders.map((header, idx) => (
                          <th key={idx}>{header}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {csvData.slice(0, 10).map((row, rowIdx) => (
                        <tr key={rowIdx}>
                          {row.map((cell, cellIdx) => (
                            <td key={cellIdx}>{cell}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {csvData.length > 10 && (
                    <div className={styles.tableFooter}>
                      Showing first 10 rows of {csvData.length} total rows
                    </div>
                  )}
                </div>
              </div>
            )}
          </>
        )}

        {/* Footer */}
        <div className={styles.footer}>
          <div className={styles.footerContent}>
            <span>Powered by</span>
            <span className={styles.footerBrand}>OpenAI</span>
            <span>×</span>
            <span className={styles.footerBrandPink}>ChromaDB</span>
            <span>×</span>
            <span className={styles.footerBrandBlue}>Firecrawl</span>
            <span>×</span>
            <span className={styles.footerBrandGreen}>FastAPI</span>
          </div>
        </div>
      </div>
    </div>
  );
}
