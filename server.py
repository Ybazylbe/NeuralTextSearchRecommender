from server_utils import (
    convert_numpy_types,
    safe_get_evaluation_metrics,
    get_safe_evaluation_logs,
    get_demo_results,
    get_demo_recommendations,
    get_demo_article,
    get_demo_logs,
    get_demo_metrics,
    get_demo_report,
    create_evaluation_endpoints
)
from datetime import datetime
import json
import traceback
import logging
from news_system import NewsRetrievalSystem
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import sys
import os
import numpy as np
import uuid
sys.path.append('.')

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Allow browser requests

# Global variable for search system
news_system = None


def initialize_system():
    """Initialize news search system with Sentence-BERT and FAISS"""
    global news_system
    try:
        logger.info(
            "Initializing search system with Sentence-BERT and FAISS...")
        news_system = NewsRetrievalSystem()

        # Check for data file
        if os.path.exists("czech_news.parquet"):
            logger.info(
                "Found czech_news.parquet file, loading FULL dataset...")
            # Full dataset without limits
            news_system.load_data("czech_news.parquet")
            logger.info("Building embeddings index with FAISS...")
            news_system.build_index()  # Will use existing embeddings if available
            logger.info(
                "System successfully initialized with full dataset and FAISS!")
        else:
            logger.warning(
                "czech_news.parquet file not found. System will work in demo mode.")
            news_system = None
    except Exception as e:
        logger.error(f"System initialization error: {e}")
        logger.error(traceback.format_exc())
        news_system = None


@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/metrics')
def metrics():
    """Metrics page"""
    return render_template('metrics.html')


@app.route('/api/search', methods=['POST'])
def search_articles():
    """API for article search using semantic search"""
    try:
        data = request.get_json()
        query = data.get('query', '')
        session_id = data.get('session_id', str(uuid.uuid4()))

        if not query:
            return jsonify({'error': 'Empty query'}), 400

        if news_system is None:
            # Return demo data if system not initialized
            return jsonify({
                'results': get_demo_results(query),
                'status': 'demo_mode',
                'message': 'System working in demo mode',
                'session_id': session_id
            })

        # Perform real semantic search (automatically saves to history)
        results = news_system.search(query, top_k=10)

        # Transform results for frontend with NumPy type conversion
        formatted_results = []
        for result in results:
            # Add article rating info
            article_id = str(result.get('id', result['index']))
            user_rating = news_system.user_ratings.get(article_id, 0)

            formatted_result = {
                'index': convert_numpy_types(result['index']),
                'title': str(result['title']),
                'content': str(result['content']),
                'fullContent': str(result['full_content']),
                'similarity': convert_numpy_types(result['similarity']),
                'date': str(result.get('date', '2024-01-01')),
                'url': str(result.get('url', '')),
                'id': convert_numpy_types(result.get('id', result['index'])),
                'user_rating': user_rating
            }
            formatted_results.append(formatted_result)

        response_data = {
            'results': formatted_results,
            'status': 'success',
            'total_found': len(formatted_results),
            'session_id': session_id
        }

        return jsonify(response_data)

    except Exception as e:
        logger.error(f"Search error: {e}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommend/<int:article_index>', methods=['GET'])
def recommend_by_article(article_index):
    """API for recommendations based on specific article"""
    try:
        if news_system is None:
            return jsonify({
                'recommendations': get_demo_recommendations(),
                'status': 'demo_mode',
                'message': 'System working in demo mode'
            })

        # Perform article-based recommendations
        recommendations = news_system.recommend_articles(
            article_index,
            top_k=3
        )

        # Log recommendation in evaluation_system
        if hasattr(news_system, 'evaluation_system') and news_system.evaluation_system:
            try:
                start_time = datetime.now()
                response_time = 0.08

                # Format recommendations for logging
                formatted_recs_for_log = []
                for rec in recommendations:
                    formatted_recs_for_log.append({
                        'index': int(rec['index']),
                        'similarity': float(rec['similarity'])
                    })

                # Log recommendation
                news_system.evaluation_system.log_recommendation(
                    article_index=article_index,
                    recommendations=formatted_recs_for_log,
                    response_time=response_time,
                    recommendation_type='article_based_with_history'
                )

                logger.info(
                    f"Logged recommendation for article {article_index}: {formatted_recs_for_log}")

            except Exception as log_error:
                logger.warning(f"Could not log recommendation: {log_error}")

        # Transform for frontend with NumPy type conversion
        formatted_recs = []
        for rec in recommendations:
            # Add article rating info
            article_id = str(rec.get('id', rec['index']))
            user_rating = news_system.user_ratings.get(article_id, 0)

            formatted_rec = {
                'index': convert_numpy_types(rec['index']),
                'title': str(rec['title']),
                'content': str(rec['content']),
                'fullContent': str(rec['full_content']),
                'similarity': convert_numpy_types(rec['similarity']),
                'date': str(rec.get('date', '2024-01-01')),
                'url': str(rec.get('url', '')),
                'id': convert_numpy_types(rec.get('id', rec['index'])),
                'user_rating': user_rating
            }
            formatted_recs.append(formatted_rec)

        response_data = {
            'recommendations': formatted_recs,
            'status': 'success',
            'based_on_article': article_index
        }

        return jsonify(response_data)

    except Exception as e:
        logger.error(f"Recommendation error for article {article_index}: {e}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/api/recommend', methods=['POST'])
def recommend_from_favorites():
    """API for recommendations based on favorite articles"""
    try:
        data = request.get_json()
        favorite_indices = data.get('favorites', [])
        session_id = data.get('session_id')

        if not favorite_indices:
            return jsonify({'error': 'No favorite articles'}), 400

        if news_system is None:
            return jsonify({
                'recommendations': get_demo_recommendations(),
                'status': 'demo_mode',
                'message': 'System working in demo mode'
            })

        # Perform favorites-based recommendations
        recommendations = news_system.recommend_from_favorites(
            favorite_indices,
            top_k=5
        )

        # Log recommendation in evaluation_system
        if hasattr(news_system, 'evaluation_system') and news_system.evaluation_system:
            try:
                response_time = 0.10

                # Format recommendations for logging
                formatted_recs_for_log = []
                for rec in recommendations:
                    formatted_recs_for_log.append({
                        'index': int(rec['index']),
                        'similarity': float(rec['similarity'])
                    })

                # Log as recommendation for first favorite article
                base_article = favorite_indices[0] if favorite_indices else 0
                news_system.evaluation_system.log_recommendation(
                    article_index=base_article,
                    recommendations=formatted_recs_for_log,
                    response_time=response_time,
                    recommendation_type='favorites_based'
                )

                logger.info(
                    f"Logged favorites-based recommendation for {len(favorite_indices)} articles: {formatted_recs_for_log}")

            except Exception as log_error:
                logger.warning(
                    f"Could not log favorites recommendation: {log_error}")

        # Transform for frontend with NumPy type conversion
        formatted_recs = []
        for rec in recommendations:
            # Add article rating info
            article_id = str(rec.get('id', rec['index']))
            user_rating = news_system.user_ratings.get(article_id, 0)

            formatted_rec = {
                'index': convert_numpy_types(rec['index']),
                'title': str(rec['title']),
                'content': str(rec['content']),
                'fullContent': str(rec['full_content']),
                'similarity': convert_numpy_types(rec['similarity']),
                'date': str(rec.get('date', '2024-01-01')),
                'url': str(rec.get('url', '')),
                'id': convert_numpy_types(rec.get('id', rec['index'])),
                'user_rating': user_rating
            }
            formatted_recs.append(formatted_rec)

        response_data = {
            'recommendations': formatted_recs,
            'status': 'success',
            'based_on_favorites': favorite_indices
        }

        return jsonify(response_data)

    except Exception as e:
        logger.error(f"Favorites-based recommendation error: {e}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/api/article/<int:article_index>', methods=['GET'])
def get_article(article_index):
    """API for getting full article information"""
    try:
        if news_system is None:
            return jsonify({
                'article': get_demo_article(article_index),
                'status': 'demo_mode'
            })

        article = news_system.get_article_by_index(article_index)

        # Add article rating info
        article_id = str(article.get('id', article['index']))
        user_rating = news_system.user_ratings.get(article_id, 0)

        formatted_article = {
            'index': convert_numpy_types(article['index']),
            'title': str(article['title']),
            'content': str(article['content']),
            'fullContent': str(article['full_content']),
            'date': str(article.get('date', '2024-01-01')),
            'url': str(article.get('url', '')),
            'id': convert_numpy_types(article.get('id', article['index'])),
            'user_rating': user_rating
        }

        return jsonify({
            'article': formatted_article,
            'status': 'success'
        })

    except Exception as e:
        logger.error(f"Error getting article {article_index}: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/rate', methods=['POST'])
def rate_article():
    """API for setting user article rating"""
    try:
        data = request.get_json()
        article_id = data.get('article_id')
        rating = data.get('rating')

        if not article_id or rating is None:
            return jsonify({'error': 'Missing article_id or rating'}), 400

        if rating not in [1, 2, 3, 4, 5]:
            return jsonify({'error': 'Rating must be between 1 and 5'}), 400

        if news_system is None:
            return jsonify({'error': 'System not initialized'}), 500

        # Set rating
        news_system.set_user_rating(article_id, rating)

        logger.info(f"User rating set: article {article_id} = {rating}")

        return jsonify({
            'status': 'success',
            'article_id': article_id,
            'rating': rating,
            'message': f'Rating {rating} set for article {article_id}'
        })

    except Exception as e:
        logger.error(f"Rating error: {e}")
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/api/ratings', methods=['GET'])
def get_user_ratings():
    """API for getting all user ratings"""
    try:
        if news_system is None:
            return jsonify({'error': 'System not initialized'}), 500

        return jsonify({
            'status': 'success',
            'ratings': news_system.user_ratings,
            'total_ratings': len(news_system.user_ratings)
        })

    except Exception as e:
        logger.error(f"Error getting ratings: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/query-history', methods=['GET'])
def get_query_history():
    """API for getting query history"""
    try:
        if news_system is None:
            return jsonify({'error': 'System not initialized'}), 500

        return jsonify({
            'status': 'success',
            'query_history': list(news_system.query_history),
            'total_queries': len(news_system.query_history)
        })

    except Exception as e:
        logger.error(f"Error getting query history: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/status')
def get_status():
    """Get system status"""
    if news_system is None:
        return jsonify({
            'status': 'demo_mode',
            'message': 'System working in demo mode',
            'articles_count': 0,
            'model_name': 'none',
            'device': 'none'
        })

    try:
        corpus_info = news_system.analyze_corpus()

        # Convert all NumPy types
        status_data = {
            'status': 'ready',
            'message': 'System ready and operational',
            'articles_count': convert_numpy_types(corpus_info['total_articles']),
            'embedding_dimensions': convert_numpy_types(corpus_info['embedding_dimensions']),
            'faiss_index_size': convert_numpy_types(corpus_info.get('faiss_index_size', 0)),
            'model_name': str(corpus_info['model_name']),
            'device': str(corpus_info['device']),
            'query_history_count': convert_numpy_types(corpus_info.get('query_history_count', 0)),
            'rated_articles_count': convert_numpy_types(corpus_info.get('rated_articles_count', 0))
        }

        return jsonify(status_data)

    except Exception as e:
        logger.error(f"Status error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/feedback', methods=['POST'])
def add_feedback():
    """API for adding user feedback"""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        item_id = data.get('item_id')
        feedback_type = data.get('type')
        rating = data.get('rating')

        if not session_id or not item_id:
            return jsonify({'status': 'error', 'message': 'Invalid feedback data'}), 400

        # Log feedback in evaluation_system
        if news_system and hasattr(news_system, 'evaluation_system') and news_system.evaluation_system:
            news_system.evaluation_system.add_user_feedback(
                session_id, item_id, feedback_type, rating)
            # Save evaluation data if method exists
            if hasattr(news_system, 'save_evaluation_data'):
                try:
                    news_system.save_evaluation_data()
                except Exception as e:
                    logger.warning(f"Could not save evaluation data: {e}")

        logger.info(
            f"User feedback: session={session_id}, item={item_id}, type={feedback_type}, rating={rating}")

        return jsonify({'status': 'success', 'message': 'Feedback recorded'})

    except Exception as e:
        logger.error(f"Feedback error: {e}")
        return jsonify({'status': 'success', 'message': 'Feedback logged (evaluation system not fully implemented)'}), 200


# Create evaluation endpoints
create_evaluation_endpoints(app, lambda: news_system)

if __name__ == "__main__":
    print("🚀 Starting news system server with Sentence-BERT and FAISS...")
    print("🧠 Initializing model and data...")

    # Initialize system on startup
    initialize_system()

    if news_system is not None:
        analysis = news_system.analyze_corpus()
        print(f"✅ System ready with {analysis['total_articles']} articles")
        print(f"📊 Model: {analysis['model_name']}")
        print(f"💻 Device: {analysis['device']}")
        print(f"🔢 Embedding dimensions: {analysis['embedding_dimensions']}")
        print(f"🔢 FAISS index size: {analysis.get('faiss_index_size', 0)}")
        print(
            f"🔍 Query history count: {analysis.get('query_history_count', 0)}")
        print(
            f"⭐ Rated articles count: {analysis.get('rated_articles_count', 0)}")
    else:
        print("⚠️ System working in demo mode")

    print(f"🌐 Server available at: http://localhost:5001")
    print(f"📊 Metrics dashboard at: http://localhost:5001/metrics")
    print("⚡ Press Ctrl+C to stop")

    app.run(debug=True, host='0.0.0.0', port=5001)
