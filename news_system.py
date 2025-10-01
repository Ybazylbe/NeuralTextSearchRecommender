import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import pickle
import torch
import faiss
import os
import time
import logging
from evaluation import NewsEvaluationSystem
import json
from collections import deque

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NewsRetrievalSystem:
    """
    News article search and recommendation system using Sentence-BERT and FAISS
    """
    
    def __init__(self, model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'):
        """
        Initialize the system
        
        Args:
            model_name: Sentence-BERT model name with multilingual support including Czech
        """
        self.model_name = model_name
        logger.info(f"Loading Sentence-BERT model: {model_name}")
        
        # Check CUDA availability
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self.device}")
        
        try:
            self.model = SentenceTransformer(model_name, device=self.device)
            logger.info("Sentence-BERT model loaded successfully")
        except Exception as e:
            logger.error(f"Model loading error: {e}")
            # Fallback to simpler model
            self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=self.device)
            logger.info("Using fallback model")
        
        self.articles_df = None
        self.article_embeddings = None
        self.faiss_index = None
        self.embedding_dim = None
        
        # File paths for persistence
        self.embeddings_file = "embeddings.npy"
        self.articles_file = "articles.pkl"
        self.faiss_index_file = "faiss_index.index"
        
        # Add evaluation system
        self.evaluation_system = NewsEvaluationSystem()
        
        # Create evaluation data file if it doesn't exist
        if not os.path.exists("evaluation_data.json"):
            self.evaluation_system.save_evaluation_data("evaluation_data.json")
        
        self.evaluation_system.load_evaluation_data("evaluation_data.json")
        
        # New: Query history and user ratings
        self.query_history = deque(maxlen=10)  # Храним последние 10 запросов
        self.user_ratings = {}  # {article_id: rating}
        self.cache_dir = "__pycache__"
        self.query_history_file = os.path.join(self.cache_dir, "query_history.json")
        self.user_ratings_file = os.path.join(self.cache_dir, "user_ratings.json")
        
        # Загружаем историю запросов и рейтинги
        self._load_user_data()
        
    def _load_user_data(self):
        """Загрузка истории запросов и пользовательских рейтингов"""
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Загрузка истории запросов
        try:
            if os.path.exists(self.query_history_file):
                with open(self.query_history_file, 'r', encoding='utf-8') as f:
                    history_data = json.load(f)
                    self.query_history = deque(history_data, maxlen=10)
        except Exception as e:
            logger.warning(f"Failed to load query history: {e}")
        
        # Загрузка рейтингов
        try:
            if os.path.exists(self.user_ratings_file):
                with open(self.user_ratings_file, 'r', encoding='utf-8') as f:
                    self.user_ratings = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load user ratings: {e}")
    
    def _save_user_data(self):
        """Сохранение истории запросов и пользовательских рейтингов"""
        try:
            # Сохранение истории запросов
            with open(self.query_history_file, 'w', encoding='utf-8') as f:
                json.dump(list(self.query_history), f, ensure_ascii=False, indent=2)
            
            # Сохранение рейтингов
            with open(self.user_ratings_file, 'w', encoding='utf-8') as f:
                json.dump(self.user_ratings, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save user data: {e}")
    
    def set_user_rating(self, article_id: int, rating: int):
        """Установить пользовательскую оценку для статьи"""
        if rating not in [1, 2, 3, 4, 5]:
            raise ValueError("Rating must be between 1 and 5")
        
        self.user_ratings[str(article_id)] = rating
        self._save_user_data()
        
        # Log rating for evaluation
        self.evaluation_system.add_user_feedback(
            session_id="user_session", 
            item_id=article_id, 
            feedback_type="rating", 
            rating=rating
        )
        
        logger.info(f"User rating set: article {article_id} = {rating}")
    
    def _filter_by_ratings(self, results: List[Dict]) -> List[Dict]:
        """Фильтрация и сортировка результатов по пользовательским рейтингам"""
        # Разделяем результаты по рейтингам
        rating_groups = {5: [], 4: [], 3: [], 0: []}  # 0 для статей без оценок
        
        for result in results:
            article_id = str(result.get('id', result.get('index')))
            rating = self.user_ratings.get(article_id, 0)
            
            # Исключаем статьи с рейтингом 1 и 2
            if rating in [1, 2]:
                continue
            
            if rating == 0:
                rating_groups[0].append(result)
            else:
                rating_groups[rating].append(result)
        
        # Объединяем в порядке приоритета: 5, 4, 3, без оценок
        filtered_results = []
        for rating in [5, 4, 3, 0]:
            filtered_results.extend(rating_groups[rating])
        
        return filtered_results

    def preprocess_text(self, text: str) -> str:
        """
        Basic text preprocessing for Sentence-BERT
        
        Args:
            text: source text
            
        Returns:
            cleaned text
        """
        if not isinstance(text, str):
            return ""
            
        # Minimal cleaning - Sentence-BERT works better with natural text
        text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
        text = re.sub(r'\s+', ' ', text)     # Normalize spaces
        text = text.strip()
        
        return text
    
    def load_data(self, parquet_path: str = "czech_news.parquet") -> pd.DataFrame:
        """
        Load FULL dataset from local Parquet file

        Args:
            parquet_path: path to local .parquet file

        Returns:
            DataFrame with preprocessed texts
        """
        logger.info(f"Loading full dataset from file: {parquet_path}")
        
        try:
            # Load full dataset without limits
            df = pd.read_parquet(parquet_path)
            
            # Check data structure
            logger.info(f"Dataset columns: {list(df.columns)}")
            logger.info(f"Full dataset size: {df.shape}")
            
            # Determine column names (adapt to different formats)
            content_col = None
            title_col = None
            
            # Search for content column
            for col in ['content', 'text', 'body', 'article']:
                if col in df.columns:
                    content_col = col
                    break
            
            # Search for title column
            for col in ['title', 'headline', 'subject']:
                if col in df.columns:
                    title_col = col
                    break
            
            if content_col is None:
                raise ValueError(f"Article text column not found. Available columns: {list(df.columns)}")
            
            logger.info(f"Using content column: {content_col}")
            if title_col:
                logger.info(f"Using title column: {title_col}")
            else:
                logger.info("Title column not found, will use content only")

            # Clean empty and short articles
            initial_count = len(df)
            df = df.dropna(subset=[content_col])
            df = df[df[content_col].str.len() > 50]  # Minimum 50 characters
            
            logger.info(f"Filtered articles: {initial_count - len(df)}")
            logger.info(f"Remaining articles for processing: {len(df)}")
            
            # Minimal preprocessing for Sentence-BERT
            logger.info("Preprocessing texts for Sentence-BERT...")
            df['processed_content'] = df[content_col].apply(self.preprocess_text)
            
            if title_col:
                df['processed_title'] = df[title_col].apply(self.preprocess_text)
                # Combine title and content for better embeddings
                df['combined_text'] = df['processed_title'] + '. ' + df['processed_content']
                df['title'] = df[title_col]
                df['content'] = df[content_col]
            else:
                df['processed_title'] = ''
                df['combined_text'] = df['processed_content']
                # Create title from first words of content
                df['title'] = df[content_col].str[:100] + '...'
                df['content'] = df[content_col]

            # Add ID if missing
            if 'id' not in df.columns:
                df['id'] = range(len(df))

            self.articles_df = df.reset_index(drop=True)
            logger.info(f"Ready to use: {len(self.articles_df)} articles")

            return self.articles_df
            
        except FileNotFoundError:
            logger.error(f"File {parquet_path} not found. Make sure the file exists.")
            raise
        except Exception as e:
            logger.error(f"Data loading error from file {parquet_path}: {e}")
            raise
    
    def _load_existing_embeddings(self) -> bool:
        """
        Try to load existing embeddings and FAISS index
        
        Returns:
            True if embeddings were loaded successfully, False otherwise
        """
        try:
            if (os.path.exists(self.embeddings_file) and 
                os.path.exists(self.articles_file) and 
                os.path.exists(self.faiss_index_file)):
                
                logger.info("Loading existing embeddings and FAISS index...")
                
                # Load embeddings
                self.article_embeddings = np.load(self.embeddings_file)
                
                # Load articles dataframe
                with open(self.articles_file, 'rb') as f:
                    self.articles_df = pickle.load(f)
                
                # Load FAISS index
                self.faiss_index = faiss.read_index(self.faiss_index_file)
                self.embedding_dim = self.article_embeddings.shape[1]
                
                logger.info(f"Loaded existing embeddings: {self.article_embeddings.shape[0]} documents, "
                           f"{self.article_embeddings.shape[1]} dimensions")
                return True
                
        except Exception as e:
            logger.warning(f"Failed to load existing embeddings: {e}")
            logger.info("Will create new embeddings...")
        
        return False
    
    def _save_embeddings(self) -> None:
        """
        Save embeddings and FAISS index to files
        """
        try:
            # Save embeddings
            np.save(self.embeddings_file, self.article_embeddings)
            
            # Save articles dataframe
            with open(self.articles_file, 'wb') as f:
                pickle.dump(self.articles_df, f)
            
            # Save FAISS index
            faiss.write_index(self.faiss_index, self.faiss_index_file)
            
            logger.info("Embeddings and FAISS index saved successfully")
            
        except Exception as e:
            logger.error(f"Failed to save embeddings: {e}")
    
    def build_index(self, force_rebuild: bool = False) -> None:
        """
        Build embeddings index using Sentence-BERT and FAISS
        
        Args:
            force_rebuild: Force rebuild even if existing embeddings are found
        """
        if self.articles_df is None:
            raise ValueError("Load data first using load_data()")
        
        # Try to load existing embeddings unless forced rebuild
        if not force_rebuild and self._load_existing_embeddings():
            # Verify that loaded data matches current articles
            if len(self.articles_df) == len(self.article_embeddings):
                logger.info("Using existing embeddings and FAISS index")
                return
            else:
                logger.warning("Article count mismatch with existing embeddings, rebuilding...")
        
        logger.info("Building Sentence-BERT embeddings index...")
        
        # Create embeddings for all articles
        texts = self.articles_df['combined_text'].tolist()
        
        logger.info(f"Creating embeddings for {len(texts)} articles...")
        
        # Batch processing for efficiency
        batch_size = 32
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch_texts, convert_to_tensor=False, show_progress_bar=True)
            embeddings.extend(batch_embeddings)
            
            if (i // batch_size + 1) % 10 == 0:
                logger.info(f"Processed batches: {i // batch_size + 1}")
        
        self.article_embeddings = np.array(embeddings, dtype=np.float32)
        self.embedding_dim = self.article_embeddings.shape[1]
        
        # Build FAISS index
        logger.info("Building FAISS index for fast similarity search...")
        self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)  # Inner Product (cosine similarity for normalized vectors)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.article_embeddings)
        self.faiss_index.add(self.article_embeddings)
        
        logger.info(f"FAISS index built: {self.faiss_index.ntotal} documents, "
                   f"{self.embedding_dim} dimensions")
        
        # Save embeddings and index
        self._save_embeddings()
    
    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Search relevant articles using semantic similarity with FAISS
        
        Args:
            query: search query
            top_k: number of results
            
        Returns:
            list of found articles with relevance scores
        """
        if self.faiss_index is None:
            raise ValueError("Build index first using build_index()")
        
        start_time = time.time()
        
        # Сохраняем запрос в историю
        self.query_history.append(query)
        self._save_user_data()
        
        # Create query embedding
        processed_query = self.preprocess_text(query)
        query_embedding = self.model.encode([processed_query], convert_to_tensor=False)
        query_embedding = np.array(query_embedding, dtype=np.float32)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search using FAISS
        similarities, indices = self.faiss_index.search(query_embedding, top_k * 3)  # Увеличиваем для фильтрации
        similarities = similarities[0]  # Get first (and only) query results
        indices = indices[0]
        
        results = []
        for idx, similarity in zip(indices, similarities):
            if similarity > 0.1:  # Relevance threshold
                article = self.articles_df.iloc[idx]
                results.append({
                    'index': int(idx),
                    'title': article['title'],
                    'content': article['content'][:300] + '...' if len(article['content']) > 300 else article['content'],
                    'full_content': article['content'],
                    'similarity': float(similarity),
                    'url': article.get('url', ''),
                    'date': article.get('date', ''),
                    'id': article.get('id', idx)
                })
        
        # Фильтруем по рейтингам и ограничиваем результат
        results = self._filter_by_ratings(results)[:top_k]
        
        response_time = time.time() - start_time
        
        # Log search for evaluation - ИСПРАВЛЕНО
        self.evaluation_system.log_search(query, results, response_time)
        
        logger.info(f"Found {len(results)} relevant articles for query: '{query}' in {response_time:.3f}s")
        return results
    
    def recommend_articles(self, article_index: int, top_k: int = 10) -> List[Dict]:
        """
        Recommend articles based on selected article and query history using FAISS
        
        Args:
            article_index: article index for recommendations
            top_k: number of recommendations
            
        Returns:
            list of recommended articles
        """
        if self.faiss_index is None:
            raise ValueError("Build index first using build_index()")
        
        if article_index >= len(self.article_embeddings):
            raise ValueError(f"Index {article_index} exceeds dataset size")
        
        start_time = time.time()
        
        # Получаем embedding выбранной статьи
        selected_embedding = self.article_embeddings[article_index:article_index+1]
        
        # Создаем комбинированный профиль на основе текущей статьи и истории запросов
        combined_embeddings = [selected_embedding[0]]
        
        # Добавляем embeddings последних запросов
        if self.query_history:
            for query in list(self.query_history)[-5:]:  # Берем последние 5 запросов
                query_embedding = self.model.encode([self.preprocess_text(query)], convert_to_tensor=False)
                combined_embeddings.append(query_embedding[0])
        
        # Создаем усредненный профиль пользователя
        if len(combined_embeddings) > 1:
            # Даем больший вес текущей статье (60%) и меньший истории запросов (40%)
            current_weight = 0.6
            history_weight = 0.4 / (len(combined_embeddings) - 1) if len(combined_embeddings) > 1 else 0
            
            weighted_embedding = current_weight * combined_embeddings[0]
            for emb in combined_embeddings[1:]:
                weighted_embedding += history_weight * emb
            
            user_profile = weighted_embedding.reshape(1, -1).astype(np.float32)
        else:
            user_profile = selected_embedding
        
        # Normalize for cosine similarity
        faiss.normalize_L2(user_profile)
        
        # Search similar articles using FAISS
        similarities, indices = self.faiss_index.search(user_profile, top_k * 3)  # Увеличиваем для фильтрации
        similarities = similarities[0]
        indices = indices[0]
        
        recommendations = []
        for idx, similarity in zip(indices, similarities):
            if idx != article_index and similarity > 0.3:  # Exclude self and apply similarity threshold
                article = self.articles_df.iloc[idx]
                recommendations.append({
                    'index': int(idx),
                    'title': article['title'],
                    'content': article['content'][:300] + '...' if len(article['content']) > 300 else article['content'],
                    'full_content': article['content'],
                    'similarity': float(similarity),
                    'url': article.get('url', ''),
                    'date': article.get('date', ''),
                    'id': article.get('id', idx)
                })
        
        # Фильтруем по рейтингам и ограничиваем результат
        recommendations = self._filter_by_ratings(recommendations)[:top_k]
        
        response_time = time.time() - start_time
        
        # Log recommendation for evaluation - ИСПРАВЛЕНО
        self.evaluation_system.log_recommendation(
            article_index, 
            recommendations, 
            response_time, 
            'article_based_with_history'
        )
        
        logger.info(f"Created {len(recommendations)} recommendations for article {article_index} with query history in {response_time:.3f}s")
        return recommendations
    
    def recommend_from_favorites(self, favorite_indices: List[int], top_k: int = 10) -> List[Dict]:
        """
        Recommend articles based on favorites using FAISS
        
        Args:
            favorite_indices: indices of favorite articles
            top_k: number of recommendations
            
        Returns:
            list of recommended articles
        """
        if self.faiss_index is None:
            raise ValueError("Build index first using build_index()")
        
        start_time = time.time()
        
        # Create user profile as average embedding of favorite articles
        favorite_embeddings = self.article_embeddings[favorite_indices]
        user_profile = np.mean(favorite_embeddings, axis=0, keepdims=True).astype(np.float32)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(user_profile)
        
        # Search similar articles using FAISS
        similarities, indices = self.faiss_index.search(user_profile, top_k * 3)  # Увеличиваем для фильтрации
        similarities = similarities[0]
        indices = indices[0]
        
        recommendations = []
        for idx, similarity in zip(indices, similarities):
            if idx not in favorite_indices and similarity > 0.2:  # Exclude favorites and apply threshold
                article = self.articles_df.iloc[idx]
                recommendations.append({
                    'index': int(idx),
                    'title': article['title'],
                    'content': article['content'][:300] + '...' if len(article['content']) > 300 else article['content'],
                    'full_content': article['content'],
                    'similarity': float(similarity),
                    'url': article.get('url', ''),
                    'date': article.get('date', ''),
                    'id': article.get('id', idx)
                })
        
        # Фильтруем по рейтингам и ограничиваем результат
        recommendations = self._filter_by_ratings(recommendations)[:top_k]
        
        response_time = time.time() - start_time
        
        # Log recommendation for evaluation - ИСПРАВЛЕНО
        self.evaluation_system.log_recommendation(
            -1,  # Special ID for favorites-based recommendations
            recommendations, 
            response_time, 
            'favorites_based'
        )
        
        logger.info(f"Created {len(recommendations)} recommendations based on favorites in {response_time:.3f}s")
        return recommendations
    
    def get_article_by_index(self, index: int) -> Dict:
        """Get full article information by index"""
        if self.articles_df is None:
            raise ValueError("Data not loaded")
        
        if index >= len(self.articles_df):
            raise ValueError(f"Index {index} exceeds dataset size")
        
        article = self.articles_df.iloc[index]
        return {
            'index': int(index),
            'title': article['title'],
            'content': article['content'],
            'full_content': article['content'],
            'url': article.get('url', ''),
            'date': article.get('date', ''),
            'id': article.get('id', index)
        }
    
    def analyze_corpus(self) -> Dict:
        """Analyze document corpus"""
        if self.articles_df is None:
            raise ValueError("Load data first")
        
        analysis = {
            'total_articles': len(self.articles_df),
            'avg_content_length': self.articles_df['content'].str.len().mean(),
            'embedding_dimensions': self.embedding_dim if self.embedding_dim else 0,
            'model_name': self.model_name,
            'device': self.device,
            'faiss_index_size': self.faiss_index.ntotal if self.faiss_index else 0,
            'query_history_count': len(self.query_history),
            'rated_articles_count': len(self.user_ratings)
        }
        
        if 'date' in self.articles_df.columns:
            analysis['date_range'] = {
                'start': self.articles_df['date'].min(),
                'end': self.articles_df['date'].max()
            }
        
        return analysis
    
    def add_user_feedback(self, session_id: str, item_id: int, feedback_type: str, rating: float):
        """Add user feedback for evaluation"""
        self.evaluation_system.add_user_feedback(session_id, item_id, feedback_type, rating)
    
    def get_evaluation_report(self, test_queries: Optional[List[Dict]] = None) -> Dict:
        """Get comprehensive evaluation report"""
        return self.evaluation_system.generate_evaluation_report(test_queries)
    
    def save_evaluation_data(self):
        """Save evaluation data to file"""
        self.evaluation_system.save_evaluation_data("evaluation_data.json")
    
    def save_model(self, filepath: str) -> None:
        """Save model and embeddings"""
        model_data = {
            'article_embeddings': self.article_embeddings,
            'articles_df': self.articles_df,
            'model_name': self.model_name,
            'device': self.device,
            'embedding_dim': self.embedding_dim
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        # Also save FAISS index separately
        if self.faiss_index:
            faiss.write_index(self.faiss_index, filepath.replace('.pkl', '_faiss.index'))
        
        logger.info(f"Model saved: {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load model"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.article_embeddings = model_data['article_embeddings']
        self.articles_df = model_data['articles_df']
        self.model_name = model_data['model_name']
        self.embedding_dim = model_data.get('embedding_dim', 
                                           self.article_embeddings.shape[1] if self.article_embeddings is not None else None)
        
        # Reload model
        self.model = SentenceTransformer(self.model_name, device=self.device)
        
        # Load FAISS index
        faiss_path = filepath.replace('.pkl', '_faiss.index')
        if os.path.exists(faiss_path):
            self.faiss_index = faiss.read_index(faiss_path)
        
        logger.info(f"Model loaded: {filepath}")