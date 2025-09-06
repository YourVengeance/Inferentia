from inference import CattleATCPredictor
import os
import json
import pandas as pd
from datetime import datetime

class CustomATCTester:
    def __init__(self):
        """Initialize the custom ATC tester"""
        try:
            self.predictor = CattleATCPredictor('best_cattle_model.pth')
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.predictor = None
    
    def test_custom_images(self):
        """Test with custom image paths"""
        print("\n🖼️  CUSTOM IMAGE TESTING")
        print("="*50)
        
        while True:
            print("\nEnter image paths (or 'back' to return to main menu):")
            
            side_path = input("Side view image path: ").strip()
            if side_path.lower() == 'back':
                return
                
            back_path = input("Back view image path: ").strip()
            if back_path.lower() == 'back':
                return
                
            udder_path = input("Udder image path (or Enter for dummy): ").strip()
            if udder_path.lower() == 'back':
                return
            
            if not udder_path:
                # Use available dummy udder image
                udder_dir = './data/udder_imgs/'
                if os.path.exists(udder_dir):
                    udder_files = [f for f in os.listdir(udder_dir) if f.endswith('.png')]
                    if udder_files:
                        udder_path = os.path.join(udder_dir, udder_files[0])
                        print(f"Using dummy udder: {udder_path}")
            
            # Validate paths
            missing_files = []
            for path, name in [(side_path, "Side"), (back_path, "Back"), (udder_path, "Udder")]:
                if not os.path.exists(path):
                    missing_files.append(f"{name}: {path}")
            
            if missing_files:
                print("❌ Missing files:")
                for missing in missing_files:
                    print(f"   {missing}")
                continue
            
            # Run prediction
            try:
                print("\n🔄 Processing images...")
                result = self.predictor.predict_single(side_path, back_path, udder_path)
                
                print(f"\n🐄 CUSTOM PREDICTION RESULTS")
                print("="*50)
                print(f"📊 ATC Score: {result['atc_score']:.2f}")
                print(f"🏆 Grade: {result['classification']['grade']}")
                print(f"📋 Category: {result['classification']['category']}")
                
                print(f"\n📏 PREDICTED MEASUREMENTS:")
                print("-"*30)
                for measurement, value in result['predicted_measurements'].items():
                    print(f"  • {measurement}: {value:.2f}")
                
                # Ask if user wants to save results
                save_choice = input(f"\n💾 Save results? (y/n): ").strip().lower()
                if save_choice == 'y':
                    self.save_single_result(result, side_path, back_path, udder_path)
                
            except Exception as e:
                print(f"❌ Error during prediction: {e}")
            
            # Ask if user wants to test another set
            again = input(f"\n🔄 Test another set of images? (y/n): ").strip().lower()
            if again != 'y':
                break
    
    def test_from_folder(self):
        """Test all images from a custom folder"""
        print("\n📁 FOLDER BATCH TESTING")
        print("="*50)
        
        side_folder = input("Enter side view folder path: ").strip()
        back_folder = input("Enter back view folder path: ").strip()
        udder_folder = input("Enter udder folder path (or Enter to use dummy): ").strip()
        
        if not udder_folder:
            udder_folder = './data/udder_imgs/'
        
        # Validate folders
        for folder, name in [(side_folder, "Side"), (back_folder, "Back"), (udder_folder, "Udder")]:
            if not os.path.exists(folder):
                print(f"❌ {name} folder not found: {folder}")
                return
        
        # Get matching images
        side_images = {f.replace('.png', '').replace('.jpg', ''): f 
                      for f in os.listdir(side_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))}
        
        back_images = {f.replace('.png', '').replace('.jpg', ''): f 
                      for f in os.listdir(back_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))}
        
        udder_images = [f for f in os.listdir(udder_folder) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Find common image numbers/names
        common_names = set(side_images.keys()) & set(back_images.keys())
        
        if not common_names:
            print("❌ No matching side and back images found!")
            return
        
        if not udder_images:
            print("❌ No udder images found!")
            return
        
        print(f"🔍 Found {len(common_names)} matching image pairs")
        print(f"📊 Available udder images: {len(udder_images)}")
        
        # Ask how many to process
        try:
            max_process = int(input(f"How many images to process? (max {len(common_names)}): "))
            max_process = min(max_process, len(common_names))
        except:
            max_process = min(5, len(common_names))
        
        # Process images
        results = []
        processed_names = list(common_names)[:max_process]
        
        print(f"\n🔄 Processing {len(processed_names)} image sets...")
        
        for i, name in enumerate(processed_names, 1):
            try:
                side_path = os.path.join(side_folder, side_images[name])
                back_path = os.path.join(back_folder, back_images[name])
                udder_path = os.path.join(udder_folder, udder_images[i % len(udder_images)])
                
                print(f"Processing {i}/{len(processed_names)}: {name}")
                
                result = self.predictor.predict_single(side_path, back_path, udder_path)
                result['image_name'] = name
                results.append(result)
                
                print(f"  ✅ {name}: ATC Score = {result['atc_score']:.2f} ({result['classification']['grade']})")
                
            except Exception as e:
                print(f"  ❌ Error processing {name}: {e}")
        
        # Display summary
        if results:
            self.display_batch_summary(results)
            
            # Save results
            save_choice = input(f"\n💾 Save batch results? (y/n): ").strip().lower()
            if save_choice == 'y':
                self.save_batch_results(results, "folder_batch")
    
    def compare_with_known_measurements(self):
        """Compare predictions with known measurements"""
        print("\n📊 COMPARISON WITH KNOWN MEASUREMENTS")
        print("="*50)
        
        print("This feature compares your model predictions with actual measurements.")
        
        # Ask for input method
        print("\nChoose input method:")
        print("1. Enter measurements manually")
        print("2. Load from Excel/CSV file")
        
        choice = input("Enter choice (1-2): ").strip()
        
        if choice == '1':
            self.manual_comparison()
        elif choice == '2':
            self.file_comparison()
        else:
            print("❌ Invalid choice")
    
    def manual_comparison(self):
        """Manual measurement comparison"""
        print("\n📝 MANUAL MEASUREMENT ENTRY")
        
        # Get image paths
        side_path = input("Side view image: ").strip()
        back_path = input("Back view image: ").strip()
        udder_path = input("Udder image (or Enter for dummy): ").strip()
        
        if not udder_path:
            udder_path = './data/udder_imgs/dummy_udder_1.png'
        
        # Get actual measurements
        print("\nEnter actual measurements:")
        measurements = {}
        measurement_names = [
            'Oblique body length (cm)',
            'Withers height(cm)',
            'Heart girth(cm)',
            'Hip length (cm)',
            'Body weight (kg)'
        ]
        
        for measure in measurement_names:
            try:
                value = float(input(f"{measure}: "))
                measurements[measure] = value
            except:
                print(f"❌ Invalid value for {measure}")
                return
        
        # Run prediction
        try:
            result = self.predictor.predict_single(side_path, back_path, udder_path)
            
            print(f"\n🔍 COMPARISON RESULTS")
            print("="*60)
            print(f"📊 Predicted ATC Score: {result['atc_score']:.2f}")
            print(f"🏆 Grade: {result['classification']['grade']}")
            
            print(f"\n📏 MEASUREMENT COMPARISON:")
            print("-"*60)
            print(f"{'Measurement':<25} {'Actual':<12} {'Predicted':<12} {'Error':<10} {'Error %'}")
            print("-"*60)
            
            for measure in measurement_names:
                actual = measurements[measure]
                predicted = result['predicted_measurements'][measure]
                error = abs(actual - predicted)
                error_pct = (error / actual) * 100 if actual != 0 else 0
                
                print(f"{measure[:24]:<25} {actual:<12.2f} {predicted:<12.2f} {error:<10.2f} {error_pct:.1f}%")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    def file_comparison(self):
        """File-based measurement comparison"""
        print("\n📄 FILE-BASED COMPARISON")
        
        file_path = input("Enter path to Excel/CSV file with measurements: ").strip()
        
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return
        
        try:
            if file_path.endswith('.xlsx'):
                df = pd.read_excel(file_path)
            else:
                df = pd.read_csv(file_path)
            
            print(f"📊 Loaded {len(df)} records")
            print(f"Columns: {list(df.columns)}")
            
            # This would need to be customized based on your file structure
            print("💡 This feature needs to be customized based on your specific file format.")
            
        except Exception as e:
            print(f"❌ Error loading file: {e}")
    
    def save_single_result(self, result, side_path, back_path, udder_path):
        """Save single prediction result"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Add image paths to result
        result['image_paths'] = {
            'side': side_path,
            'back': back_path,
            'udder': udder_path
        }
        
        filename = f"custom_prediction_{timestamp}.json"
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"💾 Results saved to: {filename}")
    
    def save_batch_results(self, results, prefix):
        """Save batch prediction results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save as JSON
        json_filename = f"{prefix}_results_{timestamp}.json"
        with open(json_filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save as CSV
        csv_data = []
        for result in results:
            row = {
                'image_name': result.get('image_name', ''),
                'atc_score': result['atc_score'],
                'grade': result['classification']['grade'],
                'category': result['classification']['category'],
                'timestamp': result['timestamp']
            }
            row.update(result['predicted_measurements'])
            csv_data.append(row)
        
        csv_filename = f"{prefix}_results_{timestamp}.csv"
        pd.DataFrame(csv_data).to_csv(csv_filename, index=False)
        
        print(f"💾 Results saved to:")
        print(f"   📄 {json_filename}")
        print(f"   📊 {csv_filename}")
    
    def display_batch_summary(self, results):
        """Display summary of batch results"""
        if not results:
            return
        
        scores = [r['atc_score'] for r in results]
        grades = [r['classification']['grade'] for r in results]
        
        print(f"\n📈 BATCH SUMMARY")
        print("="*40)
        print(f"📊 Total animals processed: {len(results)}")
        print(f"📈 Average ATC Score: {sum(scores)/len(scores):.2f}")
        print(f"📊 Score range: {min(scores):.2f} - {max(scores):.2f}")
        
        print(f"\n🏆 Grade distribution:")
        from collections import Counter
        grade_counts = Counter(grades)
        for grade, count in grade_counts.items():
            print(f"   {grade}: {count} animals")
    
    def interactive_menu(self):
        """Main interactive menu"""
        if not self.predictor:
            print("❌ Model not loaded. Cannot proceed with testing.")
            return
        
        while True:
            print(f"\n🐄 CUSTOM ATC TESTING MENU")
            print("="*40)
            print("1. 🖼️  Test custom images")
            print("2. 📁 Test from folder (batch)")
            print("3. 📊 Compare with known measurements")
            print("4. 📋 View available test images")
            print("5. 🔧 Model information")
            print("6. 🚪 Exit")
            
            choice = input(f"\nEnter your choice (1-6): ").strip()
            
            if choice == '1':
                self.test_custom_images()
            elif choice == '2':
                self.test_from_folder()
            elif choice == '3':
                self.compare_with_known_measurements()
            elif choice == '4':
                self.show_available_images()
            elif choice == '5':
                self.show_model_info()
            elif choice == '6':
                print("👋 Thank you for using Custom ATC Tester!")
                break
            else:
                print("❌ Invalid choice. Please try again.")
    
    def show_available_images(self):
        """Show available test images in dataset"""
        print(f"\n📋 AVAILABLE TEST IMAGES")
        print("="*40)
        
        directories = {
            'Side view': './data/side_view/',
            'Back view': './data/back_view/',
            'Udder images': './data/udder_imgs/'
        }
        
        for name, path in directories.items():
            if os.path.exists(path):
                files = [f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                print(f"{name}: {len(files)} images")
                if len(files) <= 10:
                    print(f"  Files: {files}")
                else:
                    print(f"  Sample files: {files[:5]} ... (and {len(files)-5} more)")
            else:
                print(f"{name}: Directory not found")
    
    def show_model_info(self):
        """Show model information"""
        print(f"\n🔧 MODEL INFORMATION")
        print("="*40)
        print("✅ Model successfully loaded")
        print("📊 Capabilities:")
        print("   • Multi-view image analysis (side, back, udder)")
        print("   • ATC score prediction (0-100)")
        print("   • Grade classification (Poor to Excellent)")
        print("   • 5 body measurements prediction")
        print("   • Batch processing support")

def main():
    """Main function to run the custom tester"""
    print("🚀 Starting Custom ATC Tester...")
    tester = CustomATCTester()
    tester.interactive_menu()

if __name__ == "__main__":
    main()
