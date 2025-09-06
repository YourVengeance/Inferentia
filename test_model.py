import os
import sys

def find_available_images():
    """Find what images are actually available"""
    side_dir = './data/side_view/'
    back_dir = './data/back_view/'
    udder_dir = './data/udder_imgs/'
    
    available_images = {
        'side': [],
        'back': [],
        'udder': []
    }
    
    # Check each directory
    for dir_path, key in [(side_dir, 'side'), (back_dir, 'back'), (udder_dir, 'udder')]:
        if os.path.exists(dir_path):
            files = [f for f in os.listdir(dir_path) if f.endswith('.png')]
            available_images[key] = sorted(files)
            print(f"{key.title()} images: {len(files)} found")
        else:
            print(f"❌ Directory not found: {dir_path}")
    
    return available_images

def test_single_animal():
    """Test the model on a single animal with error handling"""
    print("🔍 Checking available images...")
    available = find_available_images()
    
    # Try to import with correct class name
    try:
        from inference import FixedCattleATCPredictor as CattleATCPredictor
        print("✅ Successfully imported FixedCattleATCPredictor")
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\n🔧 Troubleshooting steps:")
        print("1. Check if all dependencies are installed: torch, torchvision, PIL, pandas")
        print("2. Verify model.py and config.py files exist and are valid") 
        print("3. Check if measurement_scaler.pkl exists")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False
    
    # Find a valid combination
    side_numbers = [f.replace('.png', '') for f in available['side']]
    back_numbers = [f.replace('.png', '') for f in available['back']]
    
    # Find common numbers
    common_numbers = set(side_numbers) & set(back_numbers)
    
    if not common_numbers:
        print("❌ No matching side and back images found!")
        return False
    
    # Use the first available number
    test_num = list(common_numbers)[0]
    
    # Choose udder image
    if available['udder']:
        udder_file = available['udder'][0]
    else:
        print("❌ No udder images found!")
        return False
    
    print(f"🧪 Testing with animal number: {test_num}")
    print(f"Using udder image: {udder_file}")
    
    # Initialize the predictor
    try:
        predictor = CattleATCPredictor('best_cattle_model.pth')
        
        # Test paths
        side_path = f'./data/side_view/{test_num}.png'
        back_path = f'./data/back_view/{test_num}.png'
        udder_path = f'./data/udder_imgs/{udder_file}'
        
        print(f"\n📁 Using images:")
        print(f"  Side: {side_path} - {'✅' if os.path.exists(side_path) else '❌'}")
        print(f"  Back: {back_path} - {'✅' if os.path.exists(back_path) else '❌'}")
        print(f"  Udder: {udder_path} - {'✅' if os.path.exists(udder_path) else '❌'}")
        
        # Run prediction
        result = predictor.predict_single(side_path, back_path, udder_path)
        
        print("\n🐄 ATC PREDICTION RESULTS")
        print("="*50)
        print(f"🆔 Animal ID: {test_num}")
        print(f"📊 ATC Score: {result['atc_score']:.2f}")
        print(f"🏆 Grade: {result['classification']['grade']}")
        print(f"📋 Category: {result['classification']['category']}")
        
        print("\n📏 PREDICTED MEASUREMENTS:")
        print("-"*30)
        for measurement, value in result['predicted_measurements'].items():
            print(f"  • {measurement}: {value:.2f}")
        
        print(f"\n⏰ Timestamp: {result['timestamp']}")
        
        # Compare with actual measurements if available
        try:
            import pandas as pd
            df = pd.read_excel('./data/measurements.xlsx')
            actual_row = df[df['Num'] == int(test_num)]
            
            if not actual_row.empty:
                print("\n🔍 ACTUAL vs PREDICTED COMPARISON:")
                print("-"*50)
                measurement_names = ['Oblique body length (cm)', 'Withers height(cm)',
                                   'Heart girth(cm)', 'Hip length (cm)', 'Body weight (kg)']
                
                for measure in measurement_names:
                    actual = actual_row[measure].values[0]
                    predicted = result['predicted_measurements'][measure]
                    error = abs(actual - predicted)
                    error_pct = (error / actual) * 100 if actual != 0 else 0
                    
                    print(f"  {measure}:")
                    print(f"    Actual: {actual:.1f} | Predicted: {predicted:.1f} | Error: {error:.1f} ({error_pct:.1f}%)")
                    
        except Exception as comp_e:
            print(f"⚠️  Could not load actual measurements for comparison: {comp_e}")
        
        print("\n✅ Test completed successfully!")
        return True
        
    except FileNotFoundError as e:
        if 'best_cattle_model.pth' in str(e):
            print("❌ Model file 'best_cattle_model.pth' not found!")
            print("💡 Make sure you've run training first: python train.py")
        elif 'measurement_scaler.pkl' in str(e):
            print("❌ Scaler file 'measurement_scaler.pkl' not found!")
            print("💡 Run training to generate the scaler file: python train.py")
        else:
            print(f"❌ File not found: {e}")
        return False
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        print("\n🔧 Troubleshooting steps:")
        print("1. Make sure model file 'best_cattle_model.pth' exists")
        print("2. Make sure scaler file 'measurement_scaler.pkl' exists")
        print("3. Check if all image paths are correct")
        print("4. Verify images can be opened")
        return False

def test_multiple_combinations():
    """Test multiple animal combinations"""
    try:
        from inference import FixedCattleATCPredictor as CattleATCPredictor
    except ImportError as e:
        print(f"❌ Cannot import FixedCattleATCPredictor: {e}")
        return False
    
    available = find_available_images()
    side_numbers = [f.replace('.png', '') for f in available['side']]
    back_numbers = [f.replace('.png', '') for f in available['back']]
    common_numbers = list(set(side_numbers) & set(back_numbers))
    
    if len(common_numbers) == 0:
        print("❌ No valid combinations found!")
        return False
    
    # Test up to 5 animals
    test_numbers = common_numbers[:5]
    
    try:
        predictor = CattleATCPredictor('best_cattle_model.pth')
        udder_file = available['udder'][0] if available['udder'] else None
        
        if not udder_file:
            print("❌ No udder images available!")
            return False
        
        print(f"\n🧪 Testing {len(test_numbers)} animals...")
        
        results = []
        for num in test_numbers:
            try:
                result = predictor.predict_single(
                    f'./data/side_view/{num}.png',
                    f'./data/back_view/{num}.png',
                    f'./data/udder_imgs/{udder_file}'
                )
                
                results.append({
                    'id': num,
                    'atc_score': result['atc_score'],
                    'grade': result['classification']['grade'],
                    'measurements': result['predicted_measurements']
                })
                
                print(f"🐄 Animal {num}: ATC Score = {result['atc_score']:.2f} ({result['classification']['grade']})")
                
            except Exception as e:
                print(f"❌ Error with animal {num}: {e}")
        
        # Summary
        if results:
            scores = [r['atc_score'] for r in results]
            print(f"\n📈 SUMMARY:")
            print(f"  Animals tested: {len(results)}")
            print(f"  Average ATC Score: {sum(scores)/len(scores):.2f}")
            print(f"  Score range: {min(scores):.2f} - {max(scores):.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error initializing predictor: {e}")
        return False

def check_dependencies():
    """Check if all required dependencies are available"""
    print("🔍 Checking dependencies...")
    
    dependencies = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'), 
        ('PIL', 'Pillow'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('sklearn', 'Scikit-learn'),
        ('pickle', 'Pickle')
    ]
    
    missing = []
    
    for module, name in dependencies:
        try:
            __import__(module)
            print(f"✅ {name} - OK")
        except ImportError:
            print(f"❌ {name} - Missing")
            missing.append(name)
    
    if missing:
        print(f"\n💡 Install missing dependencies:")
        print(f"   pip install {' '.join([dep.lower() for dep in missing])}")
        return False
    
    # Check for required files
    required_files = [
        'model.py', 'config.py', 'inference.py', 
        'best_cattle_model.pth', 'measurement_scaler.pkl'
    ]
    missing_files = []
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file} - Found")
        else:
            print(f"❌ {file} - Missing")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n💡 Missing files: {missing_files}")
        if 'best_cattle_model.pth' in missing_files or 'measurement_scaler.pkl' in missing_files:
            print("   Run training first: python train.py")
        return False
    
    return True

if __name__ == "__main__":
    print("🐄 ATC MODEL TESTER")
    print("="*40)
    
    # First check dependencies
    if not check_dependencies():
        print("\n❌ Dependency check failed. Please fix issues above.")
        sys.exit(1)
    
    print("\n1. Testing single animal:")
    success1 = test_single_animal()
    
    if success1:
        print("\n" + "="*40)
        print("2. Testing multiple animals:")
        test_multiple_combinations()
    else:
        print("\n❌ Single animal test failed. Skipping multiple animal test.")
