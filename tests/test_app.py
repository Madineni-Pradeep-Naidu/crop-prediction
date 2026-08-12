import unittest

from app import app


class AppRoutesTestCase(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home_with_unsupported_language_defaults_to_english(self):
        with self.client.session_transaction() as session:
            session['lang'] = 'fr'

        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Smart Crop', response.data)

    def test_predict_route_handles_missing_optional_fields(self):
        response = self.client.post('/predict', data={
            'Nitrogen': '80',
            'Phosphorus': '40',
            'Potassium': '40',
            'Temperature': '25',
            'Humidity': '65',
            'pH': '6.5',
            'Rainfall': '120',
            'Soil_Type': 'Loamy',
            'Season': 'Kharif',
            'Area': '2'
        })
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Prediction Results', response.data)


if __name__ == '__main__':
    unittest.main()
