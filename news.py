import pandas as pd
import os
import logging
from news_system import NewsRetrievalSystem

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def demo_system():
    """System demonstration with Sentence-BERT and FAISS"""
    print("=== News Search and Recommendation System Demo with Sentence-BERT and FAISS ===\n")
    
    # Initialize system
    system = NewsRetrievalSystem()
    
    try:
        # Load ALL data from local Parquet file
        print("1. Loading and preprocessing ALL data from czech_news.parquet...")
        articles = system.load_data(parquet_path="czech_news.parquet")  # Full dataset
        print(f"   Loaded {len(articles)} articles\n")
        
        # Build embeddings index
        print("2. Building Sentence-BERT embeddings index with FAISS...")
        system.build_index()
        print("   Embeddings index built with FAISS\n")
        
        # Corpus analysis
        print("3. Corpus analysis:")
        analysis = system.analyze_corpus()
        print(f"   Total articles: {analysis['total_articles']}")
        print(f"   Average length: {analysis['avg_content_length']:.0f} characters")
        print(f"   Embedding dimensions: {analysis['embedding_dimensions']}")
        print(f"   Model: {analysis['model_name']}")
        print(f"   Device: {analysis['device']}")
        print(f"   FAISS index size: {analysis['faiss_index_size']}\n")
        
        # Search demonstration
        print("4. Semantic search demonstration:")
        test_queries = ["politics", "economics", "sports", "culture"]
        
        for query in test_queries:
            print(f"\n   Query: '{query}'")
            results = system.search(query, top_k=3)
            for i, result in enumerate(results, 1):
                print(f"   {i}. [{result['similarity']:.3f}] {result['title'][:80]}...")
        
        # Article-based recommendations demo
        print("\n5. Article-based recommendations demonstration:")
        if len(articles) > 5:
            sample_article_idx = 0
            sample_article = system.get_article_by_index(sample_article_idx)
            print(f"   Base article: {sample_article['title'][:80]}...")
            
            recommendations = system.recommend_articles(sample_article_idx, top_k=3)
            print("   Similar articles:")
            for i, rec in enumerate(recommendations, 1):
                print(f"   {i}. [{rec['similarity']:.3f}] {rec['title'][:80]}...")
        
        # Favorites-based recommendations demo
        print("\n6. Favorites-based recommendations demonstration:")
        if len(articles) > 10:
            favorite_indices = [0, 2, 5]  # Sample favorite article indices
            print(f"   Based on favorite articles: {favorite_indices}")
            
            fav_recommendations = system.recommend_from_favorites(favorite_indices, top_k=3)
            print("   Recommended articles:")
            for i, rec in enumerate(fav_recommendations, 1):
                print(f"   {i}. [{rec['similarity']:.3f}] {rec['title'][:80]}...")
        
        # Generate evaluation report
        print("\n7. Evaluation report:")
        report = system.get_evaluation_report()
        
        search_perf = report.get('system_performance', {}).get('search_performance', {})
        rec_perf = report.get('system_performance', {}).get('recommendation_performance', {})
        
        print(f"   Search performance: avg_time={search_perf.get('avg_response_time', 0):.3f}s, total={search_perf.get('total_searches', 0)}")
        print(f"   Recommendation performance: avg_time={rec_perf.get('avg_response_time', 0):.3f}s, total={rec_perf.get('total_recommendations', 0)}")
        
        user_sat = report.get('user_satisfaction', {})
        if user_sat.get('total_feedback_count', 0) > 0:
            print(f"   User satisfaction: {user_sat.get('overall_satisfaction', 0):.2f}/5.0 ({user_sat.get('total_feedback_count', 0)} ratings)")
        else:
            print("   User satisfaction: No ratings yet")
        
        rec_quality = report.get('recommendation_quality', {})
        if rec_quality.get('total_recommendations_generated', 0) > 0:
            print(f"   Recommendation quality: avg_similarity={rec_quality.get('avg_similarity_score', 0):.3f}")
        
        # Save evaluation data
        system.save_evaluation_data()
        print("   Evaluation data saved to evaluation_data.json")
        
        print("\n=== Demo completed successfully ===")
        
    except FileNotFoundError:
        print("Error: czech_news.parquet file not found.")
        print("Please make sure the file is in the same folder as the script.")
        print("You can download Czech news dataset or use your own parquet file.")
    except Exception as e:
        print(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()

def create_sample_data():
    """Create sample data for testing if no real data is available"""
    print("Creating sample data for testing...")
    
    sample_articles = [
        {
            'title': 'Volby v České republice: Analýza výsledků',
            'content': 'Nejnovější volby v České republice přinesly zajímavé výsledky. Politické strany bojovaly o přízeň voličů s různými programy zaměřenými na ekonomiku, zdravotnictví a vzdělávání.',
            'date': '2024-01-15',
            'url': 'https://example.com/volby-analyza'
        },
        {
            'title': 'Ekonomická situace: Inflace a její dopady',
            'content': 'Současná ekonomická situace v zemi je ovlivněna růstem inflace. Odborníci analyzují dopady na domácnosti a navrhují možná řešení pro stabilizaci ekonomiky.',
            'date': '2024-01-14',
            'url': 'https://example.com/ekonomika-inflace'
        },
        {
            'title': 'Sportovní úspěchy: Česká reprezentace',
            'content': 'Čeští sportovci dosáhli významných úspěchů na mezinárodní scéně. Zejména v hokeji a fotbalu zaznamenáváme pozitivní výsledky, které těší fanoušky.',
            'date': '2024-01-13',
            'url': 'https://example.com/sport-uspech'
        },
        {
            'title': 'Technologické inovace v českých firmách',
            'content': 'České technologické společnosti představily nové inovace v oblasti umělé inteligence a digitalizace. Tyto pokroky posilují pozici země v technologickém sektoru.',
            'date': '2024-01-12',
            'url': 'https://example.com/tech-inovace'
        },
        {
            'title': 'Kultura a umění: Nové výstavy v Praze',
            'content': 'Pražské galerie a muzea otevírají nové výstavy současného umění. Kulturní scéna nabízí rozmanité programy pro návštěvníky všech věkových kategorií.',
            'date': '2024-01-11',
            'url': 'https://example.com/kultura-vystavy'
        }
    ]
    
    df = pd.DataFrame(sample_articles)
    df['id'] = range(len(df))
    df.to_parquet('czech_news_sample.parquet', index=False)
    
    print(f"Sample data created: {len(df)} articles saved to 'czech_news_sample.parquet'")
    return df

if __name__ == "__main__":
    print("News Retrieval System - Advanced Semantic Search and Recommendations")
    print("=" * 70)
    
    # Check if data file exists
    if not os.path.exists("czech_news.parquet"):
        print("Main data file 'czech_news.parquet' not found.")
        
        # Check for sample data
        if not os.path.exists("czech_news_sample.parquet"):
            print("Creating sample data for demonstration...")
            create_sample_data()
        
        print("Using sample data for demo. Replace with your own czech_news.parquet for full functionality.")
        demo_data_path = "czech_news_sample.parquet"
    else:
        demo_data_path = "czech_news.parquet"
    
    # Run demo with available data
    try:
        system = NewsRetrievalSystem()
        articles = system.load_data(parquet_path=demo_data_path)
        system.build_index()
        
        print(f"\nSystem initialized with {len(articles)} articles")
        print("Running demonstration...\n")
        
        demo_system()
        
    except Exception as e:
        print(f"Error running demo: {e}")
        import traceback
        traceback.print_exc()