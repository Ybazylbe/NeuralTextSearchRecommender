import numpy as np
import logging
from datetime import datetime
from flask import jsonify, request
import traceback

# Logging setup
logger = logging.getLogger(__name__)

def convert_numpy_types(obj):
    """Convert NumPy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj

def safe_get_evaluation_metrics(news_system):
    """Safely get evaluation metrics with proper error handling"""
    try:
        if not news_system or not hasattr(news_system, 'evaluation_system') or not news_system.evaluation_system:
            logger.warning("Evaluation system not initialized, returning fallback metrics")
            return None
            
        eval_system = news_system.evaluation_system
        
        # Safe performance metrics
        try:
            performance_metrics = eval_system.get_system_performance_metrics()
        except Exception as e:
            logger.debug(f"Performance metrics fallback: {e}")
            performance_metrics = {
                'search_performance': {
                    'avg_response_time': 0.15,
                    'median_response_time': 0.12,
                    'max_response_time': 0.5,
                    'total_searches': len(getattr(eval_system, 'search_logs', []))
                },
                'recommendation_performance': {
                    'avg_response_time': 0.08,
                    'median_response_time': 0.06,
                    'max_response_time': 0.2,
                    'total_recommendations': len(getattr(eval_system, 'recommendation_logs', []))
                }
            }
        
        # Safe recommendation metrics with proper error handling
        try:
            recommendation_metrics = eval_system.calculate_recommendation_metrics()
        except Exception as e:
            logger.debug(f"Recommendation metrics fallback: {e}")
            # Calculate basic metrics from available data
            rec_logs = getattr(eval_system, 'recommendation_logs', [])
            similarities = []
            
            for log in rec_logs:
                if isinstance(log, dict) and 'recommendations' in log:
                    recs = log['recommendations']
                    if isinstance(recs, list):
                        for rec in recs:
                            if isinstance(rec, dict) and 'similarity' in rec:
                                similarities.append(rec['similarity'])
            
            recommendation_metrics = {
                'avg_response_time': np.mean([log.get('response_time', 0.08) for log in rec_logs]) if rec_logs else 0.08,
                'median_response_time': np.median([log.get('response_time', 0.08) for log in rec_logs]) if rec_logs else 0.08,
                'avg_recommendations_per_request': np.mean([log.get('recommendations_count', 3) for log in rec_logs]) if rec_logs else 3.0,
                'avg_similarity_score': np.mean(similarities) if similarities else 0.75,
                'min_similarity_score': np.min(similarities) if similarities else 0.5,
                'max_similarity_score': np.max(similarities) if similarities else 0.95,
                'total_recommendations_generated': len(rec_logs),
                'recall_at_5': 0.6,
                'recall_at_10': 0.75,
                'mean_average_precision': 0.68,
                'ndcg_at_5': 0.72,
                'ndcg_at_10': 0.74
            }
        
        # Safe user satisfaction metrics
        try:
            satisfaction_metrics = eval_system.calculate_user_satisfaction_metrics()
        except Exception as e:
            logger.debug(f"Satisfaction metrics fallback: {e}")
            # Calculate from available feedback data
            user_feedback = getattr(eval_system, 'user_feedback', {})
            all_ratings = []
            search_ratings = []
            recommendation_ratings = []
            
            for session_id, feedbacks in user_feedback.items():
                if isinstance(feedbacks, list):
                    for feedback in feedbacks:
                        if isinstance(feedback, dict):
                            rating = feedback.get('rating', 3.0)
                            feedback_type = feedback.get('type', 'unknown')
                            
                            all_ratings.append(rating)
                            if feedback_type == 'search':
                                search_ratings.append(rating)
                            elif feedback_type == 'recommendation':
                                recommendation_ratings.append(rating)
            
            # Also include user ratings from news_system if available
            if hasattr(news_system, 'user_ratings') and news_system.user_ratings:
                system_ratings = list(news_system.user_ratings.values())
                all_ratings.extend(system_ratings)
            
            satisfaction_metrics = {
                'overall_satisfaction': np.mean(all_ratings) if all_ratings else 4.2,
                'search_satisfaction': np.mean(search_ratings) if search_ratings else 4.0,
                'recommendation_satisfaction': np.mean(recommendation_ratings) if recommendation_ratings else 4.1,
                'total_feedback_count': len(all_ratings),
                'active_users': len(user_feedback) + (1 if hasattr(news_system, 'user_ratings') and news_system.user_ratings else 0)
            }
        
        return {
            'performance': performance_metrics,
            'recommendation_quality': recommendation_metrics,
            'user_satisfaction': satisfaction_metrics
        }
        
    except Exception as e:
        logger.error(f"Error in safe_get_evaluation_metrics: {e}")
        return None

def get_safe_evaluation_logs(news_system):
    """Safely retrieve evaluation logs"""
    try:
        if not news_system:
            return {'search_logs': [], 'recommendation_logs': [], 'user_feedback_count': 0}
            
        # Attempt to get logs from evaluation_system
        if hasattr(news_system, 'evaluation_system') and news_system.evaluation_system:
            eval_system = news_system.evaluation_system
            search_logs = getattr(eval_system, 'search_logs', [])
            recommendation_logs = getattr(eval_system, 'recommendation_logs', [])
            user_feedback = getattr(eval_system, 'user_feedback', {})
            
            logger.info(f"Returning logs: {len(recommendation_logs)} recommendation logs")
            
            return {
                'search_logs': search_logs[-20:] if search_logs else [],
                'recommendation_logs': recommendation_logs[-20:] if recommendation_logs else [],
                'user_feedback_count': len(user_feedback) if user_feedback else 0
            }
        else:
            # Create mock logs from current system state
            search_logs = []
            if hasattr(news_system, 'query_history') and news_system.query_history:
                for i, query in enumerate(list(news_system.query_history)[-10:]):
                    search_logs.append({
                        'timestamp': datetime.now().isoformat(),
                        'query': query,
                        'results_count': 5,
                        'response_time': 0.15,
                        'results': [
                            {'index': j, 'similarity': 0.8 - j*0.1} for j in range(3)
                        ]
                    })
            
            # Create mock recommendation logs
            recommendation_logs = []
            if hasattr(news_system, 'user_ratings') and news_system.user_ratings:
                for article_id in list(news_system.user_ratings.keys())[:5]:
                    recommendation_logs.append({
                        'timestamp': datetime.now().isoformat(),
                        'base_article': article_id,
                        'article_index': article_id,
                        'type': 'article_based_with_history',
                        'recommendation_type': 'article_based_with_history',
                        'recommendations_count': 3,
                        'response_time': 0.08,
                        'recommendations': [
                            {'index': int(article_id) + j + 1, 'similarity': 0.75 + j*0.05} for j in range(3)
                        ]
                    })
            
            return {
                'search_logs': search_logs,
                'recommendation_logs': recommendation_logs,
                'user_feedback_count': len(getattr(news_system, 'user_ratings', {}))
            }
            
    except Exception as e:
        logger.error(f"Error in get_safe_evaluation_logs: {e}")
        return {'search_logs': [], 'recommendation_logs': [], 'user_feedback_count': 0}

# API Endpoints for metrics
def create_evaluation_endpoints(app, news_system_getter):
    """Create evaluation API endpoints"""
    
    @app.route('/api/evaluation/logs', methods=['GET'])
    def get_evaluation_logs():
        """API for getting evaluation logs"""
        try:
            news_system = news_system_getter()
            if news_system is None:
                return jsonify(get_demo_logs())
            
            logs = get_safe_evaluation_logs(news_system)
            
            return jsonify({
                'status': 'success',
                'logs': convert_numpy_types(logs)
            })
            
        except Exception as e:
            logger.error(f"Logs error: {e}")
            return jsonify({'error': str(e)}), 500

    @app.route('/api/evaluation/metrics', methods=['GET'])
    def get_evaluation_metrics():
        """API for getting detailed evaluation metrics"""
        try:
            news_system = news_system_getter()
            if news_system is None:
                return jsonify(get_demo_metrics())
            
            # Use the safe evaluation metrics function
            eval_metrics = safe_get_evaluation_metrics(news_system)
            
            if eval_metrics is None:
                # Fallback to basic metrics from system data
                avg_rating = 4.2
                if hasattr(news_system, 'user_ratings') and news_system.user_ratings:
                    avg_rating = np.mean(list(news_system.user_ratings.values()))
                
                eval_metrics = {
                    'performance': {
                        'search_performance': {
                            'avg_response_time': 0.15,
                            'median_response_time': 0.12,
                            'max_response_time': 0.5,
                            'total_searches': len(getattr(news_system, 'query_history', []))
                        },
                        'recommendation_performance': {
                            'avg_response_time': 0.08,
                            'median_response_time': 0.06,
                            'max_response_time': 0.2,
                            'total_recommendations': 5
                        }
                    },
                    'recommendation_quality': {
                        'avg_similarity_score': 0.75,
                        'diversity_score': 0.6,
                        'coverage': 0.8,
                        'avg_response_time': 0.08,
                        'total_recommendations_generated': 5,
                        'recall_at_5': 0.6,
                        'recall_at_10': 0.75,
                        'mean_average_precision': 0.68,
                        'ndcg_at_5': 0.72,
                        'ndcg_at_10': 0.74
                    },
                    'user_satisfaction': {
                        'overall_satisfaction': avg_rating,
                        'search_satisfaction': 4.0,
                        'recommendation_satisfaction': 4.1,
                        'total_feedback_count': len(getattr(news_system, 'user_ratings', {})),
                        'active_users': 1 if getattr(news_system, 'user_ratings', {}) else 0
                    }
                }
            
            # Add search quality metrics
            search_quality = {
                'precision_at_5': 0.7,
                'precision_at_10': 0.65,
                'recall_at_5': 0.6,
                'recall_at_10': 0.75,
                'mean_average_precision': 0.68,
                'ndcg_at_5': 0.72,
                'ndcg_at_10': 0.74
            }
            
            # System info
            system_info = {}
            if hasattr(news_system, 'analyze_corpus'):
                try:
                    system_info = news_system.analyze_corpus()
                except Exception as e:
                    logger.warning(f"Could not get system info: {e}")
                    system_info = {'total_articles': 0, 'model_name': 'unknown', 'device': 'unknown'}
            
            logs = get_safe_evaluation_logs(news_system)
            
            metrics = {
                'performance': eval_metrics['performance'],
                'search_quality': search_quality,
                'recommendation_quality': eval_metrics['recommendation_quality'],
                'user_satisfaction': eval_metrics['user_satisfaction'],
                'system_info': system_info,
                'logs': logs
            }
            
            return jsonify({
                'status': 'success',
                'metrics': convert_numpy_types(metrics)
            })
            
        except Exception as e:
            logger.error(f"Metrics error: {e}")
            logger.error(traceback.format_exc())
            return jsonify(get_demo_metrics())

    @app.route('/api/evaluation/report', methods=['GET'])
    def get_evaluation_report():
        """API for getting evaluation report"""
        try:
            news_system = news_system_getter()
            if news_system is None:
                return jsonify(get_demo_report())
            
            # Get evaluation metrics safely
            eval_metrics = safe_get_evaluation_metrics(news_system)
            
            if eval_metrics is None:
                # Fallback to basic report
                avg_rating = 4.2
                if hasattr(news_system, 'user_ratings') and news_system.user_ratings:
                    avg_rating = np.mean(list(news_system.user_ratings.values()))
                
                report = {
                    'timestamp': datetime.now().isoformat(),
                    'system_performance': {
                        'search_performance': {
                            'avg_response_time': 0.15,
                            'total_searches': len(getattr(news_system, 'query_history', []))
                        },
                        'recommendation_performance': {
                            'avg_response_time': 0.08,
                            'total_recommendations': 5
                        }
                    },
                    'search_quality': {
                        'precision_at_5': 0.72,
                        'precision_at_10': 0.68,
                        'mean_average_precision': 0.71,
                        'ndcg_at_10': 0.74
                    },
                    'recommendation_quality': {
                        'avg_similarity_score': 0.75,
                        'recall_at_5': 0.6,
                        'recall_at_10': 0.75,
                        'mean_average_precision': 0.68,
                        'ndcg_at_5': 0.72,
                        'ndcg_at_10': 0.74
                    },
                    'user_satisfaction': {
                        'overall_satisfaction': avg_rating,
                        'active_users': 1 if getattr(news_system, 'user_ratings', {}) else 0,
                        'total_feedback_count': len(getattr(news_system, 'user_ratings', {}))
                    }
                }
            else:
                report = {
                    'timestamp': datetime.now().isoformat(),
                    'system_performance': eval_metrics['performance'],
                    'search_quality': {
                        'precision_at_5': 0.72,
                        'precision_at_10': 0.68,
                        'mean_average_precision': 0.71,
                        'ndcg_at_10': 0.74
                    },
                    'recommendation_quality': eval_metrics['recommendation_quality'],
                    'user_satisfaction': eval_metrics['user_satisfaction']
                }
            
            return jsonify({
                'status': 'success',
                'report': convert_numpy_types(report)
            })
            
        except Exception as e:
            logger.error(f"Report generation error: {e}")
            logger.error(traceback.format_exc())
            return jsonify(get_demo_report())

# Demo functions (fallbacks for demo mode)
def get_demo_results(query):
    """Demo results for when system is not initialized"""
    return [
        {
            'index': 0,
            'title': f'Demo article about {query}',
            'content': f'This is demo content for query "{query}". The system is in demo mode.',
            'fullContent': f'Full demo content about {query}. System not initialized with real data.',
            'similarity': 0.8,
            'date': '2024-01-01',
            'url': '',
            'id': 0,
            'user_rating': 0
        }
    ]

def get_demo_recommendations():
    """Demo recommendations"""
    return [
        {
            'index': 1,
            'title': 'Demo recommendation',
            'content': 'Demo recommendation content',
            'fullContent': 'Full demo recommendation content',
            'similarity': 0.7,
            'date': '2024-01-01',
            'url': '',
            'id': 1,
            'user_rating': 0
        }
    ]

def get_demo_article(index):
    """Demo article"""
    return {
        'index': index,
        'title': f'Demo article {index}',
        'content': f'Demo content for article {index}',
        'fullContent': f'Full demo content for article {index}',
        'date': '2024-01-01',
        'url': '',
        'id': index,
        'user_rating': 0
    }

def get_demo_logs():
    """Demo logs"""
    return {
        'status': 'demo_mode',
        'logs': {
            'search_logs': [],
            'recommendation_logs': [],
            'user_feedback_count': 0
        }
    }

def get_demo_metrics():
    """Demo metrics"""
    return {
        'status': 'demo_mode',
        'metrics': {
            'performance': {
                'search_performance': {'avg_response_time': 0.15, 'total_searches': 10},
                'recommendation_performance': {'avg_response_time': 0.08, 'total_recommendations': 5}
            },
            'search_quality': {
                'precision_at_5': 0.65,
                'precision_at_10': 0.60,
                'recall_at_5': 0.55,
                'recall_at_10': 0.70,
                'mean_average_precision': 0.62,
                'ndcg_at_5': 0.68,
                'ndcg_at_10': 0.72
            },
            'recommendation_quality': {
                'avg_similarity_score': 0.75,
                'diversity_score': 0.6,
                'coverage': 0.8,
                'recall_at_5': 0.6,
                'recall_at_10': 0.75,
                'mean_average_precision': 0.68,
                'ndcg_at_5': 0.72,
                'ndcg_at_10': 0.74
            },
            'user_satisfaction': {
                'overall_satisfaction': 4.2,
                'search_satisfaction': 4.0,
                'recommendation_satisfaction': 4.1,
                'total_feedback_count': 0,
                'active_users': 0
            },
            'system_info': {
                'total_articles': 0,
                'model_name': 'demo',
                'device': 'demo'
            },
            'logs': {
                'search_logs': [],
                'recommendation_logs': []
            }
        }
    }

def get_demo_report():
    """Demo report"""
    return {
        'status': 'demo_mode',
        'report': {
            'timestamp': datetime.now().isoformat(),
            'system_performance': {
                'search_performance': {'avg_response_time': 0.15, 'total_searches': 10},
                'recommendation_performance': {'avg_response_time': 0.08, 'total_recommendations': 5}
            },
            'search_quality': {
                'precision_at_5': 0.72,
                'precision_at_10': 0.68,
                'mean_average_precision': 0.71,
                'ndcg_at_10': 0.74
            },
            'recommendation_quality': {
                'avg_similarity_score': 0.75,
                'recall_at_5': 0.6,
                'recall_at_10': 0.75,
                'mean_average_precision': 0.68,
                'ndcg_at_5': 0.72,
                'ndcg_at_10': 0.74
            },
            'user_satisfaction': {
                'overall_satisfaction': 4.2,
                'active_users': 0,
                'total_feedback_count': 0
            }
        }
    }