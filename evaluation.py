import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import json
import logging

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NewsEvaluationSystem:
    """
    System for evaluating search and recommendation quality
    """
    
    def __init__(self):
        self.search_logs = []
        self.recommendation_logs = []
        self.user_feedback = {}
        
    def calculate_precision_at_k(self, relevant_items: List[int], retrieved_items: List[int], k: int) -> float:
        """Calculates Precision@k"""
        if k <= 0 or not retrieved_items:
            return 0.0
        
        retrieved_k = retrieved_items[:k]
        relevant_retrieved = len(set(relevant_items) & set(retrieved_k))
        return relevant_retrieved / min(k, len(retrieved_k))
    
    def calculate_recall_at_k(self, relevant_items: List[int], retrieved_items: List[int], k: int) -> float:
        """Calculates Recall@k"""
        if not relevant_items or k <= 0:
            return 0.0
            
        retrieved_k = retrieved_items[:k]
        relevant_retrieved = len(set(relevant_items) & set(retrieved_k))
        return relevant_retrieved / len(relevant_items)
    
    def calculate_average_precision(self, relevant_items: List[int], retrieved_items: List[int]) -> float:
        """Calculates Average Precision"""
        if not relevant_items or not retrieved_items:
            return 0.0
        
        relevant_set = set(relevant_items)
        precision_sum = 0.0
        relevant_count = 0
        
        for i, item in enumerate(retrieved_items, 1):
            if item in relevant_set:
                relevant_count += 1
                precision_sum += relevant_count / i
        
        return precision_sum / len(relevant_items) if relevant_items else 0.0
    
    def calculate_ndcg_at_k(self, relevant_scores: Dict[int, float], retrieved_items: List[int], k: int) -> float:
        """Calculates NDCG@k"""
        if k <= 0 or not retrieved_items:
            return 0.0
        
        retrieved_k = retrieved_items[:k]
        
        # DCG calculation
        dcg = 0.0
        for i, item in enumerate(retrieved_k):
            relevance = relevant_scores.get(item, 0.0)
            if relevance > 0:
                dcg += relevance / np.log2(i + 2)  # i+2 because log2(1) = 0
        
        # IDCG calculation
        sorted_relevances = sorted(relevant_scores.values(), reverse=True)[:k]
        idcg = 0.0
        for i, relevance in enumerate(sorted_relevances):
            if relevance > 0:
                idcg += relevance / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def calculate_ndcg(self, results: List[Dict], relevance_scores: Dict[int, float], k: int = 10) -> float:
        """Helper method for backward compatibility - calculates NDCG@k from results"""
        if not results or not relevance_scores:
            return 0.0
        
        retrieved_items = [r.get('id', r.get('index')) for r in results]
        return self.calculate_ndcg_at_k(relevance_scores, retrieved_items, k)
    
    def calculate_mean_reciprocal_rank(self, queries_results: List[Tuple[List[int], List[int]]]) -> float:
        """Calculates MRR (Mean Reciprocal Rank)"""
        if not queries_results:
            return 0.0
        
        mrr_sum = 0.0
        for relevant_items, retrieved_items in queries_results:
            relevant_set = set(relevant_items)
            for i, item in enumerate(retrieved_items, 1):
                if item in relevant_set:
                    mrr_sum += 1.0 / i
                    break
        
        return mrr_sum / len(queries_results)
    
    def log_search(self, query: str, results: List[Dict], response_time: float, user_feedback: Optional[Dict] = None):
        """Logs search results"""
        try:
            search_log = {
                'timestamp': datetime.now().isoformat(),
                'query': query,
                'results_count': len(results),
                'response_time': response_time,
                'results': [],
                'user_feedback': user_feedback or {}
            }
            
            # Safe processing of results
            for r in results:
                if isinstance(r, dict):
                    result_entry = {
                        'index': r.get('index', 0),
                        'similarity': r.get('similarity', 0.0)
                    }
                    search_log['results'].append(result_entry)
            
            self.search_logs.append(search_log)
            
        except Exception as e:
            logger.error(f"Error logging search: {e}")
    
    def log_recommendation(self, article_index: int, recommendations: List[Dict], response_time: float, 
                          recommendation_type: str = 'article_based', user_feedback: Optional[Dict] = None):
        """Logs recommendations"""
        try:
            rec_log = {
                'timestamp': datetime.now().isoformat(),
                'base_article': article_index,
                'type': recommendation_type,
                'recommendations_count': len(recommendations),
                'response_time': response_time,
                'recommendations': [],
                'user_feedback': user_feedback or {}
            }
            
            # Safe processing of recommendations
            for r in recommendations:
                if isinstance(r, dict):
                    rec_entry = {
                        'index': r.get('index', 0),
                        'similarity': r.get('similarity', 0.0)
                    }
                    rec_log['recommendations'].append(rec_entry)
            
            self.recommendation_logs.append(rec_log)
            
        except Exception as e:
            logger.error(f"Error logging recommendation: {e}")
    
    def add_user_feedback(self, session_id: str, item_id: int, feedback_type: str, rating: float):
        """Adds user feedback"""
        try:
            if session_id not in self.user_feedback:
                self.user_feedback[session_id] = []
            
            feedback_entry = {
                'timestamp': datetime.now().isoformat(),
                'item_id': item_id,
                'type': feedback_type,  # 'search', 'recommendation'
                'rating': rating  # 0-1 or 1-5 scale
            }
            
            self.user_feedback[session_id].append(feedback_entry)
            
        except Exception as e:
            logger.error(f"Error adding user feedback: {e}")
    
    def calculate_search_metrics(self, test_queries: List[Dict]) -> Dict:
        """
        Calculates search metrics
        test_queries: List[{'query': str, 'relevant_items': List[int], 'relevance_scores': Dict[int, float]}]
        """
        if not test_queries:
            return {
                'precision_at_5': 0.0,
                'precision_at_10': 0.0,
                'recall_at_5': 0.0,
                'recall_at_10': 0.0,
                'mean_average_precision': 0.0,
                'ndcg_at_5': 0.0,
                'ndcg_at_10': 0.0,
                'total_queries_evaluated': 0
            }
        
        precision_at_5 = []
        precision_at_10 = []
        recall_at_5 = []
        recall_at_10 = []
        average_precisions = []
        ndcg_at_5 = []
        ndcg_at_10 = []
        
        for query_data in test_queries:
            try:
                query = query_data.get('query', '')
                relevant_items = query_data.get('relevant_items', [])
                relevance_scores = query_data.get('relevance_scores', {})
                
                # Find results for query from logs
                query_results = [log for log in self.search_logs if log.get('query') == query]
                if not query_results:
                    continue
                
                latest_result = query_results[-1]  # Take latest result
                results_data = latest_result.get('results', [])
                
                # Extract retrieved items safely
                retrieved_items = []
                for r in results_data:
                    if isinstance(r, dict) and 'index' in r:
                        retrieved_items.append(r['index'])
                
                # Calculate metrics
                if relevant_items:
                    precision_at_5.append(self.calculate_precision_at_k(relevant_items, retrieved_items, 5))
                    precision_at_10.append(self.calculate_precision_at_k(relevant_items, retrieved_items, 10))
                    recall_at_5.append(self.calculate_recall_at_k(relevant_items, retrieved_items, 5))
                    recall_at_10.append(self.calculate_recall_at_k(relevant_items, retrieved_items, 10))
                    average_precisions.append(self.calculate_average_precision(relevant_items, retrieved_items))
                
                if relevance_scores:
                    ndcg_at_5.append(self.calculate_ndcg_at_k(relevance_scores, retrieved_items, 5))
                    ndcg_at_10.append(self.calculate_ndcg_at_k(relevance_scores, retrieved_items, 10))
                    
            except Exception as e:
                logger.warning(f"Error processing query {query_data.get('query', 'unknown')}: {e}")
                continue
        
        metrics = {
            'precision_at_5': np.mean(precision_at_5) if precision_at_5 else 0.0,
            'precision_at_10': np.mean(precision_at_10) if precision_at_10 else 0.0,
            'recall_at_5': np.mean(recall_at_5) if recall_at_5 else 0.0,
            'recall_at_10': np.mean(recall_at_10) if recall_at_10 else 0.0,
            'mean_average_precision': np.mean(average_precisions) if average_precisions else 0.0,
            'ndcg_at_5': np.mean(ndcg_at_5) if ndcg_at_5 else 0.0,
            'ndcg_at_10': np.mean(ndcg_at_10) if ndcg_at_10 else 0.0,
            'total_queries_evaluated': len([p for p in precision_at_5 if p is not None])
        }
        
        return metrics
    
    def calculate_recommendation_metrics(self) -> Dict:
        """Calculates recommendation metrics - ROBUST VERSION"""
        try:
            if not self.recommendation_logs:
                return {
                    'avg_response_time': 0.0,
                    'median_response_time': 0.0,
                    'avg_recommendations_per_request': 0.0,
                    'avg_similarity_score': 0.0,
                    'min_similarity_score': 0.0,
                    'max_similarity_score': 0.0,
                    'total_recommendations_generated': 0
                }
            
            response_times = []
            similarities = []
            recommendations_counts = []
            
            for log in self.recommendation_logs:
                if not isinstance(log, dict):
                    continue
                    
                # Safe access to response time
                if 'response_time' in log and isinstance(log['response_time'], (int, float)):
                    response_times.append(float(log['response_time']))
                
                # Safe access to recommendations count
                if 'recommendations_count' in log and isinstance(log['recommendations_count'], (int, float)):
                    recommendations_counts.append(int(log['recommendations_count']))
                
                # Safe access to recommendations with proper error handling
                recommendations = log.get('recommendations', [])
                if isinstance(recommendations, list):
                    for r in recommendations:
                        if isinstance(r, dict) and 'similarity' in r:
                            try:
                                sim_value = float(r['similarity'])
                                similarities.append(sim_value)
                            except (ValueError, TypeError):
                                continue
            
            # Calculate metrics safely
            metrics = {
                'avg_response_time': float(np.mean(response_times)) if response_times else 0.0,
                'median_response_time': float(np.median(response_times)) if response_times else 0.0,
                'avg_recommendations_per_request': float(np.mean(recommendations_counts)) if recommendations_counts else 0.0,
                'avg_similarity_score': float(np.mean(similarities)) if similarities else 0.0,
                'min_similarity_score': float(np.min(similarities)) if similarities else 0.0,
                'max_similarity_score': float(np.max(similarities)) if similarities else 0.0,
                'total_recommendations_generated': len(self.recommendation_logs)
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating recommendation metrics: {e}")
            return {
                'avg_response_time': 0.0,
                'median_response_time': 0.0,
                'avg_recommendations_per_request': 0.0,
                'avg_similarity_score': 0.0,
                'min_similarity_score': 0.0,
                'max_similarity_score': 0.0,
                'total_recommendations_generated': 0
            }
    
    def calculate_user_satisfaction_metrics(self) -> Dict:
        """Calculates user satisfaction metrics - ROBUST VERSION"""
        try:
            if not self.user_feedback:
                return {
                    'overall_satisfaction': 0.0,
                    'search_satisfaction': 0.0,
                    'recommendation_satisfaction': 0.0,
                    'total_feedback_count': 0,
                    'active_users': 0
                }
            
            all_ratings = []
            search_ratings = []
            recommendation_ratings = []
            
            for session_id, feedbacks in self.user_feedback.items():
                if not isinstance(feedbacks, list):
                    continue
                    
                for feedback in feedbacks:
                    if not isinstance(feedback, dict):
                        continue
                    
                    # Safe access to feedback fields
                    try:
                        rating = feedback.get('rating', 0)
                        rating = float(rating) if rating is not None else 0.0
                        feedback_type = feedback.get('type', 'unknown')
                        
                        all_ratings.append(rating)
                        
                        if feedback_type == 'search':
                            search_ratings.append(rating)
                        elif feedback_type == 'recommendation':
                            recommendation_ratings.append(rating)
                            
                    except (ValueError, TypeError) as e:
                        logger.debug(f"Skipping invalid feedback entry: {e}")
                        continue
            
            metrics = {
                'overall_satisfaction': float(np.mean(all_ratings)) if all_ratings else 0.0,
                'search_satisfaction': float(np.mean(search_ratings)) if search_ratings else 0.0,
                'recommendation_satisfaction': float(np.mean(recommendation_ratings)) if recommendation_ratings else 0.0,
                'total_feedback_count': len(all_ratings),
                'active_users': len(self.user_feedback)
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating user satisfaction metrics: {e}")
            return {
                'overall_satisfaction': 0.0,
                'search_satisfaction': 0.0,
                'recommendation_satisfaction': 0.0,
                'total_feedback_count': 0,
                'active_users': 0
            }
    
    def get_system_performance_metrics(self) -> Dict:
        """Gets system performance metrics"""
        try:
            search_times = []
            for log in self.search_logs:
                if isinstance(log, dict) and 'response_time' in log:
                    try:
                        search_times.append(float(log['response_time']))
                    except (ValueError, TypeError):
                        continue
            
            rec_times = []
            for log in self.recommendation_logs:
                if isinstance(log, dict) and 'response_time' in log:
                    try:
                        rec_times.append(float(log['response_time']))
                    except (ValueError, TypeError):
                        continue
            
            metrics = {
                'search_performance': {
                    'avg_response_time': float(np.mean(search_times)) if search_times else 0.0,
                    'median_response_time': float(np.median(search_times)) if search_times else 0.0,
                    'max_response_time': float(np.max(search_times)) if search_times else 0.0,
                    'total_searches': len(search_times)
                },
                'recommendation_performance': {
                    'avg_response_time': float(np.mean(rec_times)) if rec_times else 0.0,
                    'median_response_time': float(np.median(rec_times)) if rec_times else 0.0,
                    'max_response_time': float(np.max(rec_times)) if rec_times else 0.0,
                    'total_recommendations': len(rec_times)
                }
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating performance metrics: {e}")
            return {
                'search_performance': {
                    'avg_response_time': 0.0,
                    'median_response_time': 0.0,
                    'max_response_time': 0.0,
                    'total_searches': 0
                },
                'recommendation_performance': {
                    'avg_response_time': 0.0,
                    'median_response_time': 0.0,
                    'max_response_time': 0.0,
                    'total_recommendations': 0
                }
            }
    
    def generate_evaluation_report(self, test_queries: Optional[List[Dict]] = None) -> Dict:
        """Generates full system evaluation report"""
        try:
            report = {
                'timestamp': datetime.now().isoformat(),
                'system_performance': self.get_system_performance_metrics(),
                'user_satisfaction': self.calculate_user_satisfaction_metrics(),
                'recommendation_quality': self.calculate_recommendation_metrics()
            }
            
            if test_queries:
                report['search_quality'] = self.calculate_search_metrics(test_queries)
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating evaluation report: {e}")
            return {
                'timestamp': datetime.now().isoformat(),
                'error': f'Failed to generate report: {str(e)}',
                'system_performance': {'search_performance': {'total_searches': 0}, 'recommendation_performance': {'total_recommendations': 0}},
                'user_satisfaction': {'overall_satisfaction': 0.0, 'active_users': 0},
                'recommendation_quality': {'avg_similarity_score': 0.0}
            }
    
    def save_evaluation_data(self, filepath: str):
        """Saves evaluation data"""
        evaluation_data = {
            'search_logs': self.search_logs,
            'recommendation_logs': self.recommendation_logs,
            'user_feedback': self.user_feedback
        }
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(evaluation_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Evaluation data saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save evaluation data: {e}")
    
    def load_evaluation_data(self, filepath: str):
        """Loads evaluation data"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                evaluation_data = json.load(f)
            
            self.search_logs = evaluation_data.get('search_logs', [])
            self.recommendation_logs = evaluation_data.get('recommendation_logs', [])
            self.user_feedback = evaluation_data.get('user_feedback', {})
            
            logger.info(f"Evaluation data loaded from {filepath}")
        except FileNotFoundError:
            logger.info(f"No existing evaluation data found at {filepath}")
        except Exception as e:
            logger.error(f"Error loading evaluation data: {e}")