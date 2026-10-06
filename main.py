from writer import run as run_writer
from analyst import run as run_analyst
from researcher import run as run_researcher
from anthropic_client import session_summary

MENU = """
=== SMM Kontent Laboratoriyası ===
1. Ssenari yaz (Writer agenti)
2. Instagram hesabın haqqında soruş (Analyst agenti)
3. Trend mövzuları tap (Researcher agenti)
0. Çıxış
"""

def main():
    while True:
        print(MENU)
        choice = input("Seçim edin: ").strip()

        try:
            if choice == "1":
                run_writer()
            elif choice == "2":
                run_analyst()
            elif choice == "3":
                run_researcher()
            elif choice == "0":
                print("Sağ ol!")
                print(session_summary())
                break
            else:
                print("Yanlış seçim, yenidən cəhd edin.")
        except Exception as e:
            # Any API/network failure lands here — report it and keep the menu alive.
            print(f"\nXəta: {e}\n")

if __name__ == "__main__":
    main()
