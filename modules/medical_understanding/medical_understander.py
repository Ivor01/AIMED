from modules.medical_understanding.extractor import MedicalExtractor


class MedicalUnderstander:
    def __init__(self, validator=None):
        self.extractor = MedicalExtractor()
        

    def understand(self, diarized_transcript) -> dict:

        extracted = self.extractor.extract(diarized_transcript)
        
        return extracted