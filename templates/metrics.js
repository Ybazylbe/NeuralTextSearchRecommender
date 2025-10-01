// metrics.js - JavaScript functionality for the Metrics Dashboard

// Global variables for storing metrics data
let currentMetrics = null;
let isLoading = false;

// Tab switching functionality
function showTab(tabName) {
    // Remove active class from all tabs and buttons
    document.querySelectorAll('.tab-pane').forEach(pane => {
        pane.classList.remove('active');
    });
    document.querySelectorAll('.tab-button').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Add active class to selected tab and button
    document.getElementById(tabName).classList.add('active');
    event.target.classList.add('active');
}

// API endpoints (adjust these based on your backend)
const API_BASE = '/api/metrics';
const ENDPOINTS = {
    status: `${API_BASE}/status`,
    core: `${API_BASE}/core`,
    recommendations: `${API_BASE}/recommendations`,
    logs: `${API_BASE}/logs`,
    report: `${API_BASE}/report`
};

// Initialize the dashboard when page loads
document.addEventListener('DOMContentLoaded', function() {
    loadInitialMetrics();
    
    // Set up auto-refresh every 30 seconds for status
    setInterval(refreshStatusMetrics, 30000);
});

// Load initial metrics on page load
async function loadInitialMetrics() {
    await Promise.all([
        refreshStatusMetrics(),
        refreshCoreMetrics(),
        refreshRecommendationMetrics()
    ]);
}

// Refresh system status metrics
async function refreshStatusMetrics() {
    try {
        const response = await fetch(ENDPOINTS.status);
        if (!response.ok) throw new Error('Failed to fetch status');
        
        const data = await response.json();
        updateStatusDisplay(data);
    } catch (error) {
        console.error('Error fetching status metrics:', error);
        updateStatusDisplay({
            status: 'Error',
            description: 'Unable to fetch system status',
            articles_count: 0,
            model_device: 'Unknown',
            avg_response_time: 0
        });
    }
}

// Update status display elements
function updateStatusDisplay(data) {
    const statusEl = document.getElementById('systemStatus');
    const descEl = document.getElementById('systemDescription');
    const articlesEl = document.getElementById('articlesCount');
    const modelEl = document.getElementById('modelDevice');
    const responseTimeEl = document.getElementById('avgResponseTime');
    
    if (statusEl) {
        statusEl.textContent = data.status || 'Unknown';
        statusEl.className = 'metric-value';
        
        // Add status indicator styling
        if (data.status === 'Ready') {
            statusEl.innerHTML = `<span class="status-indicator status-ready">✅ ${data.status}</span>`;
        } else if (data.status === 'Demo Mode') {
            statusEl.innerHTML = `<span class="status-indicator status-demo">⚠️ ${data.status}</span>`;
        } else {
            statusEl.innerHTML = `<span class="status-indicator status-error">❌ ${data.status}</span>`;
        }
    }
    
    if (descEl) descEl.textContent = data.description || 'System status information';
    if (articlesEl) articlesEl.textContent = formatNumber(data.articles_count || 0);
    if (modelEl) modelEl.textContent = data.model_device || 'Unknown';
    if (responseTimeEl) responseTimeEl.textContent = `${(data.avg_response_time || 0).toFixed(2)}s`;
}

// Refresh core operations metrics
async function refreshCoreMetrics() {
    if (isLoading) return;
    isLoading = true;
    
    try {
        showLoading('currentQueryDisplay');
        showLoading('searchAvgTime', 'comparison-value');
        
        const response = await fetch(ENDPOINTS.core);
        if (!response.ok) throw new Error('Failed to fetch core metrics');
        
        const data = await response.json();
        updateCoreMetricsDisplay(data);
    } catch (error) {
        console.error('Error fetching core metrics:', error);
        showError('currentQueryDisplay', 'Failed to load core metrics');
    } finally {
        isLoading = false;
    }
}

// Update core metrics display
function updateCoreMetricsDisplay(data) {
    // Update current query display
    const currentQueryEl = document.getElementById('currentQueryDisplay');
    if (currentQueryEl) {
        if (data.current_query) {
            currentQueryEl.innerHTML = `
                <div class="query-display">
                    <div class="query-text">${escapeHtml(data.current_query.query)}</div>
                    <div class="query-timestamp">Executed: ${formatTimestamp(data.current_query.timestamp)}</div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: ${data.current_query.success_rate || 0}%"></div>
                    </div>
                    <div>Response Time: ${data.current_query.response_time || 0}s | Results: ${data.current_query.results_count || 0}</div>
                </div>
            `;
        } else {
            currentQueryEl.innerHTML = '<div class="no-data-message">No recent query data available</div>';
        }
    }
    
    // Update overall statistics
    updateElement('searchAvgTime', (data.stats?.avg_search_time || 0).toFixed(2));
    updateElement('recAvgTime', (data.stats?.avg_recommendation_time || 0).toFixed(2));
    updateElement('totalSearches', formatNumber(data.stats?.total_searches || 0));
    updateElement('totalRecs', formatNumber(data.stats?.total_recommendations || 0));
}

// Refresh recommendation metrics
async function refreshRecommendationMetrics() {
    if (isLoading) return;
    isLoading = true;
    
    try {
        showLoading('currentRecDisplay');
        
        const response = await fetch(ENDPOINTS.recommendations);
        if (!response.ok) throw new Error('Failed to fetch recommendation metrics');
        
        const data = await response.json();
        updateRecommendationMetricsDisplay(data);
    } catch (error) {
        console.error('Error fetching recommendation metrics:', error);
        showError('currentRecDisplay', 'Failed to load recommendation metrics');
    } finally {
        isLoading = false;
    }
}

// Update recommendation metrics display
function updateRecommendationMetricsDisplay(data) {
    // Update current recommendation evaluation
    const currentRecEl = document.getElementById('currentRecDisplay');
    if (currentRecEl) {
        if (data.current_evaluation) {
            const eval_ = data.current_evaluation;
            currentRecEl.innerHTML = `
                <div class="query-display">
                    <div class="query-text">${escapeHtml(eval_.query)}</div>
                    <div class="query-timestamp">Evaluated: ${formatTimestamp(eval_.timestamp)}</div>
                    <div class="metric-comparison">
                        <div class="comparison-item">
                            <div class="comparison-value">${(eval_.recall_5 || 0).toFixed(3)}</div>
                            <div class="comparison-label">Recall@5</div>
                        </div>
                        <div class="comparison-item">
                            <div class="comparison-value">${(eval_.recall_10 || 0).toFixed(3)}</div>
                            <div class="comparison-label">Recall@10</div>
                        </div>
                        <div class="comparison-item">
                            <div class="comparison-value">${(eval_.map_score || 0).toFixed(3)}</div>
                            <div class="comparison-label">MAP</div>
                        </div>
                        <div class="comparison-item">
                            <div class="comparison-value">${(eval_.ndcg_5 || 0).toFixed(3)}</div>
                            <div class="comparison-label">NDCG@5</div>
                        </div>
                    </div>
                </div>
            `;
        } else {
            currentRecEl.innerHTML = '<div class="no-data-message">No recent recommendation evaluation available</div>';
        }
    }
    
    // Update overall recommendation statistics
    const stats = data.overall_stats || {};
    updateElement('avgRecall5', (stats.avg_recall_5 || 0).toFixed(3));
    updateElement('avgRecall10', (stats.avg_recall_10 || 0).toFixed(3));
    updateElement('avgMAP', (stats.avg_map || 0).toFixed(3));
    updateElement('avgNDCG5', (stats.avg_ndcg_5 || 0).toFixed(3));
    updateElement('avgNDCG10', (stats.avg_ndcg_10 || 0).toFixed(3));
    updateElement('avgSimilarity', (stats.avg_similarity || 0).toFixed(3));
}

// Refresh activity logs
async function refreshLogs() {
    if (isLoading) return;
    isLoading = true;
    
    try {
        showLoading('logsContainer');
        
        const response = await fetch(ENDPOINTS.logs);
        if (!response.ok) throw new Error('Failed to fetch logs');
        
        const data = await response.json();
        updateLogsDisplay(data);
    } catch (error) {
        console.error('Error fetching logs:', error);
        showError('logsContainer', 'Failed to load activity logs');
    } finally {
        isLoading = false;
    }
}

// Update logs display
function updateLogsDisplay(data) {
    const logsEl = document.getElementById('logsContainer');
    if (!logsEl) return;
    
    if (data.logs && data.logs.length > 0) {
        logsEl.innerHTML = data.logs.map(log => `
            <div class="log-entry">
                <div class="timestamp">${formatTimestamp(log.timestamp)}</div>
                <div class="query">${escapeHtml(log.action)}: ${escapeHtml(log.query || 'N/A')}</div>
                <div class="stats">
                    <span>Duration: ${log.duration || 0}s</span>
                    <span>Status: ${log.status || 'Unknown'}</span>
                    ${log.results_count ? `<span>Results: ${log.results_count}</span>` : ''}
                    ${log.error ? `<span style="color: #e74c3c;">Error: ${escapeHtml(log.error)}</span>` : ''}
                </div>
            </div>
        `).join('');
    } else {
        logsEl.innerHTML = '<div class="no-data-message">No activity logs available</div>';
    }
}

// Generate full system report
async function generateReport() {
    if (isLoading) return;
    isLoading = true;
    
    try {
        showLoading('evaluationReport');
        
        const response = await fetch(ENDPOINTS.report);
        if (!response.ok) throw new Error('Failed to generate report');
        
        const data = await response.json();
        updateReportDisplay(data);
    } catch (error) {
        console.error('Error generating report:', error);
        showError('evaluationReport', 'Failed to generate system report');
    } finally {
        isLoading = false;
    }
}

// Update report display
function updateReportDisplay(data) {
    const reportEl = document.getElementById('evaluationReport');
    if (!reportEl) return;
    
    const report = data.report || {};
    reportEl.innerHTML = `
        <div class="metric-comparison">
            <div class="comparison-item">
                <div class="comparison-value">${report.overall_health || 'Unknown'}</div>
                <div class="comparison-label">System Health</div>
            </div>
            <div class="comparison-item">
                <div class="comparison-value">${(report.performance_score || 0).toFixed(1)}/10</div>
                <div class="comparison-label">Performance Score</div>
            </div>
            <div class="comparison-item">
                <div class="comparison-value">${(report.accuracy_score || 0).toFixed(1)}%</div>
                <div class="comparison-label">Accuracy Score</div>
            </div>
            <div class="comparison-item">
                <div class="comparison-value">${formatNumber(report.total_queries || 0)}</div>
                <div class="comparison-label">Total Queries Processed</div>
            </div>
        </div>
        
        <div style="margin-top: 2rem;">
            <h4>📋 Summary</h4>
            <div style="background: white; padding: 1rem; border-radius: 10px; margin-top: 1rem;">
                <p><strong>System Status:</strong> ${report.status_summary || 'No summary available'}</p>
                <p><strong>Performance:</strong> ${report.performance_summary || 'No performance data'}</p>
                <p><strong>Recommendations:</strong> ${report.recommendations_summary || 'No recommendation data'}</p>
                ${report.issues && report.issues.length > 0 ? `
                    <p><strong>Issues Detected:</strong></p>
                    <ul style="margin-left: 1rem; margin-top: 0.5rem;">
                        ${report.issues.map(issue => `<li style="color: #e74c3c;">${escapeHtml(issue)}</li>`).join('')}
                    </ul>
                ` : '<p><strong>Issues:</strong> No issues detected</p>'}
            </div>
        </div>
        
        <div style="margin-top: 1.5rem; text-align: center;">
            <small style="color: #666;">Report generated: ${formatTimestamp(new Date().toISOString())}</small>
        </div>
    `;
}

// Utility functions
function showLoading(elementId, className = '') {
    const element = document.getElementById(elementId);
    if (element) {
        if (className) {
            element.className = className;
        }
        element.innerHTML = '<div class="loading-spinner"></div>';
    }
}

function showError(elementId, message) {
    const element = document.getElementById(elementId);
    if (element) {
        element.innerHTML = `<div class="no-data-message" style="color: #e74c3c;">${escapeHtml(message)}</div>`;
    }
}

function updateElement(elementId, value) {
    const element = document.getElementById(elementId);
    if (element) {
        element.textContent = value;
    }
}

function formatNumber(num) {
    if (num >= 1000000) {
        return (num / 1000000).toFixed(1) + 'M';
    } else if (num >= 1000) {
        return (num / 1000).toFixed(1) + 'K';
    }
    return num.toString();
}

function formatTimestamp(timestamp) {
    if (!timestamp) return 'Unknown';
    
    const date = new Date(timestamp);
    const now = new Date();
    const diffMs = now - date;
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMins / 60);
    const diffDays = Math.floor(diffHours / 24);
    
    if (diffMins < 1) {
        return 'Just now';
    } else if (diffMins < 60) {
        return `${diffMins} min${diffMins !== 1 ? 's' : ''} ago`;
    } else if (diffHours < 24) {
        return `${diffHours} hour${diffHours !== 1 ? 's' : ''} ago`;
    } else if (diffDays < 7) {
        return `${diffDays} day${diffDays !== 1 ? 's' : ''} ago`;
    } else {
        return date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
    }
}

function escapeHtml(unsafe) {
    if (typeof unsafe !== 'string') return unsafe;
    
    return unsafe
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

// Export functions for testing (if needed)
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        showTab,
        refreshStatusMetrics,
        refreshCoreMetrics,
        refreshRecommendationMetrics,
        refreshLogs,
        generateReport,
        formatNumber,
        formatTimestamp,
        escapeHtml
    };
}

// Additional utility functions for enhanced functionality

// Auto-refresh functionality
function startAutoRefresh(intervalMs = 60000) {
    setInterval(async () => {
        if (!isLoading) {
            await refreshStatusMetrics();
            
            // Only refresh current tab content to avoid interrupting user
            const activeTab = document.querySelector('.tab-pane.active');
            if (activeTab) {
                switch (activeTab.id) {
                    case 'core':
                        await refreshCoreMetrics();
                        break;
                    case 'recommendations':
                        await refreshRecommendationMetrics();
                        break;
                    case 'logs':
                        await refreshLogs();
                        break;
                }
            }
        }
    }, intervalMs);
}

// Keyboard shortcuts
document.addEventListener('keydown', function(event) {
    // Ctrl/Cmd + R to refresh current tab
    if ((event.ctrlKey || event.metaKey) && event.key === 'r') {
        event.preventDefault();
        
        const activeTab = document.querySelector('.tab-pane.active');
        if (activeTab) {
            switch (activeTab.id) {
                case 'core':
                    refreshCoreMetrics();
                    break;
                case 'recommendations':
                    refreshRecommendationMetrics();
                    break;
                case 'logs':
                    refreshLogs();
                    break;
            }
        }
    }
    
    // Number keys to switch tabs
    if (event.key >= '1' && event.key <= '3') {
        const tabIndex = parseInt(event.key) - 1;
        const tabButtons = document.querySelectorAll('.tab-button');
        if (tabButtons[tabIndex]) {
            tabButtons[tabIndex].click();
        }
    }
});

// Visual feedback for user actions
function showNotification(message, type = 'info') {
    // Create notification element
    const notification = document.createElement('div');
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        color: white;
        font-weight: 600;
        z-index: 1000;
        animation: slideIn 0.3s ease;
        max-width: 300px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.2);
    `;
    
    // Set background color based on type
    switch (type) {
        case 'success':
            notification.style.background = '#2ecc71';
            break;
        case 'error':
            notification.style.background = '#e74c3c';
            break;
        case 'warning':
            notification.style.background = '#f39c12';
            break;
        default:
            notification.style.background = '#3498db';
    }
    
    notification.textContent = message;
    document.body.appendChild(notification);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => {
            if (notification.parentNode) {
                notification.parentNode.removeChild(notification);
            }
        }, 300);
    }, 3000);
}

// Add CSS for notifications
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes slideOut {
        from { transform: translateX(0); opacity: 1; }
        to { transform: translateX(100%); opacity: 0; }
    }
`;
document.head.appendChild(style);

// Enhanced error handling with user feedback
const originalFetch = window.fetch;
window.fetch = async function(...args) {
    try {
        const response = await originalFetch.apply(this, args);
        if (!response.ok) {
            showNotification(`Server error: ${response.status}`, 'error');
        }
        return response;
    } catch (error) {
        showNotification('Network error: Please check your connection', 'error');
        throw error;
    }
};

// Initialize auto-refresh when DOM is ready
document.addEventListener('DOMContentLoaded', function() {
    // Start auto-refresh after initial load
    setTimeout(() => {
        startAutoRefresh(30000); // Refresh every 30 seconds
    }, 5000);
    
    // Show welcome notification
    setTimeout(() => {
        showNotification('Metrics dashboard loaded successfully', 'success');
    }, 1000);
});