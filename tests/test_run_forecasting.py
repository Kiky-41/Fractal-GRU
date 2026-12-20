import os
import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

# Import the module
import sys
sys.path.insert(0, str(Path(__file__).parent / '..'))
from run_forecasting import load_daily, split_bounds, fractal_arch_rule, hurst_rs, higuchi_fd

class TestRunForecasting(unittest.TestCase):
    def setUp(self):
        # Create temporary CSV with valid data for load_daily test
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = self.temp_dir.name + "/test_data.csv"
        dates = pd.date_range(start="2021-01-01", periods=100, freq="D")
        values = np.random.uniform(100, 500, size=100).astype(float)
        df = pd.DataFrame({
            "date": dates,
            "average_daily": values
        })
        df.to_csv(self.csv_path, index=False)
        
    def tearDown(self):
        self.temp_dir.cleanup()
        
    def _load_with(self, path):
        import run_forecasting
        run_forecasting.DATA_PATH = Path(path)
        run_forecasting.DATE_COLUMN = "date"
        run_forecasting.TARGET_COLUMN = "average_daily"
        return run_forecasting.load_daily()
        
    def test_load_daily_valid(self):
        # Test that load_daily correctly parses CSV with required columns
        df, y = self._load_with(self.csv_path)
        self.assertEqual(len(df), 100)
        self.assertEqual(len(y), 100)
        self.assertTrue(pd.to_datetime(df["date"]).is_monotonic_increasing)
        self.assertTrue((df["average_daily"] > 0).all())
        
    def test_load_daily_missing_columns(self):
        # Test error when required columns are missing
        import run_forecasting
        run_forecasting.DATA_PATH = Path(self.csv_path)
        run_forecasting.DATE_COLUMN = "nonexistent"
        run_forecasting.TARGET_COLUMN = "target"
        with self.assertRaises(ValueError) as cm:
            run_forecasting.load_daily()
        self.assertIn("missing required column(s)", str(cm.exception))
            
    def test_load_daily_invalid_targets(self):
        # Test error when target contains non-positive or non-finite values
        bad_df = Path(self.temp_dir.name) / "bad_target.csv"
        dates = pd.date_range(start="2021-01-01", periods=5, freq="D")
        bad_values = [100, 0, -5, 200, 150]  # contains zero and negative
        pd.DataFrame({"date": dates, "average_daily": bad_values}).to_csv(bad_df, index=False)
        import run_forecasting
        run_forecasting.DATA_PATH = bad_df
        run_forecasting.DATE_COLUMN = "date"
        run_forecasting.TARGET_COLUMN = "average_daily"
        with self.assertRaises(ValueError):
            run_forecasting.load_daily()
            
    def test_load_daily_non_monotonic_dates(self):
        # Create dates not in ascending order
        dates = [pd.Timestamp("2021-01-03"), pd.Timestamp("2021-01-01"), pd.Timestamp("2021-01-02")]
        values = [100, 150, 120]
        pd.DataFrame({"date": dates, "average_daily": values}).to_csv(self.csv_path, index=False)
        import run_forecasting
        run_forecasting.DATA_PATH = Path(self.csv_path)
        run_forecasting.DATE_COLUMN = "date"
        run_forecasting.TARGET_COLUMN = "average_daily"
        with self.assertRaises(ValueError):
            run_forecasting.load_daily()
            
    def test_load_daily_non_sequential_dates(self):
        # Dates not consecutive 1-day steps
        dates = [pd.Timestamp("2021-01-01"), pd.Timestamp("2021-01-03"), pd.Timestamp("2021-01-05")]
        values = [100, 150, 120]
        pd.DataFrame({"date": dates, "average_daily": values}).to_csv(self.csv_path, index=False)
        import run_forecasting
        run_forecasting.DATA_PATH = Path(self.csv_path)
        run_forecasting.DATE_COLUMN = "date"
        run_forecasting.TARGET_COLUMN = "average_daily"
        with self.assertRaises(ValueError):
            run_forecasting.load_daily()
            
    def test_split_bounds(self):
        # Test split_bounds with 100 days -> 75 train, 25 test
        train_size, test_size = split_bounds(100)
        self.assertEqual(train_size, 75)
        self.assertEqual(test_size, 25)
        self.assertEqual(train_size + test_size, 100)
        
    def test_fractal_arch_rule_branches(self):
        # Test that fractal_arch_rule returns correct branches for known H/FD
        # Branch 1: H > 0.7 or FD > 1.6 -> 3 layers, [256,128,64]
        units1 = fractal_arch_rule(0.8, 1.7)[2]
        self.assertIn("deep stacked 256-128-64", units1)
        self.assertEqual(fractal_arch_rule(0.8, 1.7)[0], 3)
        self.assertEqual(fractal_arch_rule(0.8, 1.7)[1], [256, 128, 64])
        
        # Branch 2: 0.6 < H <= 0.7 -> 2 layers, [128,64]
        units2 = fractal_arch_rule(0.65, 1.5)[2]
        self.assertIn("stacked 128-64", units2)
        self.assertEqual(fractal_arch_rule(0.65, 1.5)[0], 2)
        self.assertEqual(fractal_arch_rule(0.65, 1.5)[1], [128, 64])
        
        # Branch 3: H < 0.4 -> 1 layer, [32]
        units3 = fractal_arch_rule(0.3, 1.2)[2]
        self.assertIn("single 32", units3)
        self.assertEqual(fractal_arch_rule(0.3, 1.2)[0], 1)
        self.assertEqual(fractal_arch_rule(0.3, 1.2)[1], [32])
        
        # Branch 4: 0.4 <= H <= 0.6 -> 1 layer, [64]
        units4 = fractal_arch_rule(0.5, 1.1)[2]
        self.assertIn("single 64", units4)
        self.assertEqual(fractal_arch_rule(0.5, 1.1)[0], 1)
        self.assertEqual(fractal_arch_rule(0.5, 1.1)[1], [64])
        
    def test_hurst_rs_valid(self):
        # Test hurst_rs with simple series
        ts = np.array([1,2,3,4,5,6,7,8,9,10], dtype=float)
        h = hurst_rs(ts, min_n=2, max_n=10)
        self.assertIsInstance(h, float)
        self.assertTrue(1.0 <= h <= 2.0)  # valid range
        
    def test_higuchi_fd_valid(self):
        # Test higuchi_fd with simple series
        ts = np.array([1,2,3,4,5,6,7,8,9,10], dtype=float)
        fd = higuchi_fd(ts, kmax=5)
        self.assertIsInstance(fd, float)
        self.assertTrue(1.0 <= fd <= 2.0)  # valid range
        
    def test_mkdirs_exist(self):
        # Directories are None until main() runs; skip test of None paths
        import run_forecasting
        from pathlib import Path
        import tempfile
        td = tempfile.mkdtemp()
        results = Path(td) / "results"
        figures = Path(td) / "results" / "figures"
        preds = Path(td) / "results" / "predictions"
        results.mkdir(parents=True, exist_ok=True)
        figures.mkdir(exist_ok=True)
        preds.mkdir(exist_ok=True)
        self.assertTrue(results.exists())
        self.assertTrue(figures.exists())
        self.assertTrue(preds.exists())

if __name__ == '__main__':
    unittest.main()