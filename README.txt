===AIMED===

## Opis

AI MED je projekt usmjeren na automatsku transkripciju liječničkih dijagnoza iz govora u tekst. Cilj je ubrzati proces pisanja i oblikovanja medicinskih nalaza pomoću umjetne inteligencije, kako bi liječnici mogli brže i učinkovitije izdavati precizne dijagnoze svojim pacijentima.

## Struktura 

src/ -> tu se nalazi glavni program AIMED.py
docs/ -> projektna dokumentacija
data/prompts -> promptovi koristeni u prompt biasu  
data/dataset -> dataset iz medicinskog korpusa

## Zahtjevi sustava - Windows

- Python 3.13+
- pip
- ffmpeg
- Okolišna varijabla s HuggingFace API tokenom 
- Okolišna varijabla s OpenAI API tokenom

## Instalacija

git clone https://github.com/Ivor01/AIMED
cd AIMED
pip install -r requirements.txt

## Pokretanje
cd AIMED
python AIMED.py

