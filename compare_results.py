import pandas as pd
from inference import CattleATCPredictor
import numpy as np

def compare_predictions_with_actual():
    """Compare model predictions with actual measurements"""
    
    predictor = CattleATCPredictor('best_cattle_model.pth')
    
    # Load actual data
    df = pd.read_excel('./data/measurements.xlsx')
    
    comparisons = []
    
    for _, row in df.iterrows():
        num = row['Num']
        
        # Check if images exist
        side_path = f'./data/side_view/{num}.png'
        back_path = f'./data/back_view/{num}.png'
        udder_path = './data/udder_imgs/dummy_udder_1.png'
        
        if os.path.exists(side_path) and os.path.exists(back_path):
            try:
                # Get prediction
                result = predictor.predict_single(side_path, back_path, udder_path)
                
                # Compare measurements
                comparison = {
                    'animal_id': num,
                    'predicted_atc_score': result['atc_score']
                }
                
                measurement_names = ['Oblique body length (cm)', 'Withers height(cm)', 
                                   'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)']
                
                for measure in measurement_names:
                    actual = row[measure]
                    predicted = result['predicted_measurements'][measure]
                    error = abs(actual - predicted)
                    error_pct = (error / actual) * 100
                    
                    comparison.update({
                        f'actual_{measure}': actual,
                        f'predicted_{measure}': predicted,
                        f'error_{measure}': error,
                        f'error_pct_{measure}': error_pct
                    })
                
                comparisons.append(comparison)
                
            except Exception as e:
                print(f"Error processing animal {num}: {e}")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(comparisons)
    comparison_df.to_csv('prediction_comparison.csv', index=False)
    
    # Calculate statistics
    print("📊 PREDICTION ACCURACY ANALYSIS")
    print("="*50)
    
    measurement_names = ['Oblique body length (cm)', 'Withers height(cm)', 
                        'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)']
    
    for measure in measurement_names:
        error_col = f'error_pct_{measure}'
        if error_col in comparison_df.columns:
            avg_error = comparison_df[error_col].mean()
            print(f"{measure}:")
            print(f"  Average Error: {avg_error:.2f}%")
    
    print(f"\n💾 Detailed comparison saved to: prediction_comparison.csv")
    
    return comparison_df

if __name__ == "__main__":
    compare_predictions_with_actual()
