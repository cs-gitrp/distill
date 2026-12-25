import time

import pytest
from distill_learning.pii_rules import Span, find, iban_check, luhn, verhoeff, without_overlaps


def kinds(text):
    return [(s.kind, text[s.start : s.end]) for s in find(text)]


def test_check_digits():
    assert verhoeff("2363") == 0 and verhoeff("2364") != 0  # the scheme's published example
    assert luhn("4111111111111111") == 0 and luhn("4111111111111112") != 0
    assert iban_check("GB29NWBK60161331926819") == 1 and iban_check("GB29NWBK60161331926818") != 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tel.9876543210, or (+91) 98765 43210.", ["PHONE", "PHONE"]),
        ("९८७६५४३२१० पर कॉल करें", ["PHONE"]),
        ("write to a.b+c@mail.example.co.in!", ["EMAIL"]),
        ("9876543210@ybl", ["UPI"]),
        ("GSTIN 27ABCPD1234E1Z5 and its PAN ABCPD1234E", ["GSTIN", "PAN"]),
        ("4111 1111 1111 1111", ["CARD"]),
        ("my passport number is K1234567", ["PASSPORT"]),
        ("mh12ab1234 is parked", ["VEHICLE"]),
        ("password: hunter2 and key sk-abcdefghijklmnopqrstuv", ["SECRET", "SECRET"]),
        ("mera otp hai 482913", ["SECRET"]),
    ],
)
def test_found(text, expected):
    assert [k for k, _ in kinds(text)] == expected


@pytest.mark.parametrize(
    "text",
    [
        "Order 482913, invoice 100045678912, Rs 1,25,000 on 12/03/2026",
        "Section 80C of the 1961 Act, clause 14.2.3, pages 100-250",
        "2000 1234 5678",  # Aadhaar-shaped, wrong check digit
        "4111 1111 1111 1112",  # card-shaped, wrong check digit
        "It scored 0.9876543210 on the test",
        "The pin was round and the secret garden bloomed",
        "ID 12345678901234567890123",
        "contact me @ybl on the forum",
    ],
)
def test_ordinary_text_is_left_alone(text):
    assert kinds(text) == []


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("Call me on +1 (415) 555-2671 today", "PHONE", "+1 (415) 555-2671"),
        ("ring +44 20 7946 0958.", "PHONE", "+44 20 7946 0958"),
        ("ring +44 (0)20 7946 0958", "PHONE", "+44 (0)20 7946 0958"),
        ("dial 0044 20 7946 0958", "PHONE", "0044 20 7946 0958"),
        ("dial 00442079460958", "PHONE", "00442079460958"),
        ("+971 50 123 4567 is mine", "PHONE", "+971 50 123 4567"),
        ("+4915123456789", "PHONE", "+4915123456789"),
        ("+33.1.23.45.67.89", "PHONE", "+33.1.23.45.67.89"),
        ("tel:+14155552671", "PHONE", "+14155552671"),
        ("(+91) 98765 43210", "PHONE", "(+91) 98765 43210"),
        ("+44\u00a020\u00a07946\u00a00958", "PHONE", "+44\u00a020\u00a07946\u00a00958"),
        ("(415) 555-2671", "PHONE", "(415) 555-2671"),
        ("415-555-2671", "PHONE", "415-555-2671"),
        ("415.555.2671.", "PHONE", "415.555.2671"),
        ("reach me at 415 555 2671", "PHONE", "415 555 2671"),
        ("1-415-555-2671", "PHONE", "1-415-555-2671"),
        ("on WhatsApp it is 919876543210", "PHONE", "919876543210"),
        ("my phone number is 020 7946 0958", "PHONE", "020 7946 0958"),
        ("Mobile: 4155552671", "PHONE", "4155552671"),
        ("my SSN is 123-45-6789", "SSN", "123-45-6789"),
        ("123-45-6789", "SSN", "123-45-6789"),
        ("social security number: 123456789", "SSN", "123456789"),
        ("IBAN GB29 NWBK 6016 1331 9268 19 is mine", "IBAN", "GB29 NWBK 6016 1331 9268 19"),
        ("pay DE89370400440532013000 now", "IBAN", "DE89370400440532013000"),
        ("voter id ABC1234567", "VOTER_ID", "ABC1234567"),
        ("ABC1234567 is my voter id", "VOTER_ID", "ABC1234567"),
        ("EPIC No.: abc1234567", "VOTER_ID", "abc1234567"),
        ("driving licence MH12 20110012345", "DRIVING_LICENCE", "MH12 20110012345"),
        ("he showed MH-1420110062821", "DRIVING_LICENCE", "MH-1420110062821"),
        ("driver's license number is D123-4567-8901", "DRIVING_LICENCE", "D123-4567-8901"),
        ("driving licence: MORGA657054SM9IJ", "DRIVING_LICENCE", "MORGA657054SM9IJ"),
        ("account number 50100234567891", "BANK_ACCOUNT", "50100234567891"),
        ("Account number\n50100234567891", "BANK_ACCOUNT", "50100234567891"),
        ("A/C no. 5010 0234 5678 91", "BANK_ACCOUNT", "5010 0234 5678 91"),
        ("credit my HDFC account, it is 50100234567891", "BANK_ACCOUNT", "50100234567891"),
        ("50100234567891 is my savings account", "BANK_ACCOUNT", "50100234567891"),
        ("मेरा खाता नंबर 50100234567891 है", "BANK_ACCOUNT", "50100234567891"),
        ("account number: 12345678", "BANK_ACCOUNT", "12345678"),
        ("Passport No: K1234567", "PASSPORT", "K1234567"),
        ("Passport: K1234567", "PASSPORT", "K1234567"),
        ("passport number: K1234567", "PASSPORT", "K1234567"),
        ("Passport #K1234567", "PASSPORT", "K1234567"),
        ("passport no K1234567", "PASSPORT", "K1234567"),
        ("K1234567 is my passport number", "PASSPORT", "K1234567"),
        ("her passport, number 925665416", "PASSPORT", "925665416"),
        ("my Aadhaar is 1234 5678 9012", "AADHAAR", "1234 5678 9012"),
        ("PAN is abcpd 1234 e", "PAN", "abcpd 1234 e"),
        ("card number 4111 1111 1111 1112", "CARD", "4111 1111 1111 1112"),
        ("UPI id asha.k@newbank", "UPI", "asha.k@newbank"),
        ("22 BH 1234 AA is parked", "VEHICLE", "22 BH 1234 AA"),
        ("+91 (0)22 2654 3210", "PHONE", "+91 (0)22 2654 3210"),
        ("+91 (0) 22 26543210", "PHONE", "+91 (0) 22 26543210"),
        ("Ph: 4155552671", "PHONE", "4155552671"),
        ("Phone 2: 4155552671", "PHONE", "4155552671"),
        ("call 4155552671 after six", "PHONE", "4155552671"),
        ("ac no 50100234567891", "BANK_ACCOUNT", "50100234567891"),
        ("AC NO: 50100234567891", "BANK_ACCOUNT", "50100234567891"),
        ("Ac/No 50100234567891", "BANK_ACCOUNT", "50100234567891"),
        ("a/c50100234567891", "BANK_ACCOUNT", "50100234567891"),
        ("A/c No50100234567891", "BANK_ACCOUNT", "50100234567891"),
        ("my passport is 12345678", "PASSPORT", "12345678"),
        ("Passport C01X00T47", "PASSPORT", "C01X00T47"),
        ("Passport\nNumber: K1234567", "PASSPORT", "K1234567"),
        ("Document type: Passport\nIssued in Pune\nDocument number: K1234567", "PASSPORT", "K1234567"),
        ("ID proof: Voter ID\nID no: ABC1234567", "VOTER_ID", "ABC1234567"),
        ("UAN 100123456789", "ID_NUMBER", "100123456789"),
        ("ABHA number 12-3456-7890-1234", "ID_NUMBER", "12-3456-7890-1234"),
        ("ration card 1234567890", "ID_NUMBER", "1234567890"),
        ("Aadhaar VID 9123 4567 8902 2345", "AADHAAR", "9123 4567 8902 2345"),
        ("Emirates ID 784-1990-1234567-1", "ID_NUMBER", "784-1990-1234567-1"),
        ("NRIC S1234567D", "ID_NUMBER", "S1234567D"),
        ("CNIC 42101-1234567-1", "ID_NUMBER", "42101-1234567-1"),
        ("CPF 111.444.777-35", "ID_NUMBER", "111.444.777-35"),
        ("National Insurance number QQ 12 34 56 C", "ID_NUMBER", "QQ 12 34 56 C"),
        ("TFN 123 456 782", "ID_NUMBER", "123 456 782"),
    ],
)
def test_a_detail_is_found_whole_and_called_what_it_is(text, kind, value):
    assert kinds(text) == [(kind, value)]


@pytest.mark.parametrize(
    ("number", "kind"),
    [
        ("9876543210", "PHONE"), ("234123412346", "AADHAAR"), ("Aadhaar 2341 2341 2346", "AADHAAR"),
        ("4111 1111 1111 1111", "CARD"), ("account number 50100234567891", "BANK_ACCOUNT"), ("SSN 123-45-6789", "SSN"),
        ("MH12AB1234", "VEHICLE"), ("OTP 482913", "SECRET"),
    ],
)  # fmt: skip
@pytest.mark.parametrize("after", ["Ms Kulkarni", "ms asha", "MS Road", "Mr Rao", "Rupees 5000 paid"])
def test_a_title_or_an_amount_after_a_number_does_not_make_it_an_everyday_one(number, kind, after):
    assert [k for k, _ in kinds(f"{number} {after}")] == [kind]


@pytest.mark.parametrize("before", ["Emma Price", "Kumar RS", "Li Po", "SP:", "Ref.", "Booking no.", "Complaint no."])
def test_a_name_or_a_number_to_call_before_a_phone_number_does_not_hide_it_from_us(before):
    assert kinds(f"{before} 9876543210") == [("PHONE", "9876543210")]


@pytest.mark.parametrize(
    ("before", "number", "kind"),
    [
        ("Document type: Aadhaar\nDocument number:", "2341 2341 2346", "AADHAAR"),
        ("Aadhaar card, document no.", "234123412346", "AADHAAR"),
        ("Application no.", "234123412346", "AADHAAR"),
        ("KYC document number:", "4111 1111 1111 1111", "CARD"),
        ("transaction id", "4111 1111 1111 1111", "CARD"),
    ],
)
def test_a_right_check_digit_counts_for_more_than_the_words_document_or_transaction(before, number, kind):
    assert kinds(f"{before} {number}") == [(kind, number)]


@pytest.mark.parametrize(
    ("text", "kind", "values"),
    [
        ("The passports are K1234567 and K7654321.", "PASSPORT", ["K1234567", "K7654321"]),
        ("Passports K1234567 (Asha), K7654321 (Rohan)", "PASSPORT", ["K1234567", "K7654321"]),
        ("account numbers 5010023456 and 5010023457", "BANK_ACCOUNT", ["5010023456", "5010023457"]),
        ("account 50100234567891 (HDFC) / 501002345678 (SBI)", "BANK_ACCOUNT", ["50100234567891", "501002345678"]),
        (
            "Account numbers:\n1. 50100234567891\n2. 50100234567892",
            "BANK_ACCOUNT",
            ["50100234567891", "50100234567892"],
        ),
        ("voter ids ABC1234567 and XYZ7654321", "VOTER_ID", ["ABC1234567", "XYZ7654321"]),
        ("Aadhaar 1234 5678 9012 aur 2345 6789 0123", "AADHAAR", ["1234 5678 9012", "2345 6789 0123"]),
        ("phones: 4155552671, 2125552672", "PHONE", ["4155552671", "2125552672"]),
        ("| Passport |\n|---|\n| K1234567 |\n| K7654321 |", "PASSPORT", ["K1234567", "K7654321"]),
        ('Name,Phone\n"Rao, A",4155552671\nRohan,2125552672', "PHONE", ["4155552671", "2125552672"]),
        ("| Account | Balance |\n|---|---|\n| 50100234567891 | 1512345678 |", "BANK_ACCOUNT", ["50100234567891"]),
        ("Name\tSSN\nAsha\t123456789", "SSN", ["123456789"]),
        ("These are the rows, as asked:\nname,account no\nAsha,501002345678", "BANK_ACCOUNT", ["501002345678"]),
        (
            "| User | Password |\n|---|---|\n| asha | hunter22 |\n| rohan | qwerty99 |",
            "SECRET",
            ["hunter22", "qwerty99"],
        ),
        ("user,otp\nasha,482913\nrohan,738291", "SECRET", ["482913", "738291"]),
        ("OTPs 482913 and 738291", "SECRET", ["482913", "738291"]),
        ("Passwords: Asha@123, Kul@456", "SECRET", ["Asha@123", "Kul@456"]),
        ("backup codes: 8f3k-9qlm, 2hd8-77aa", "SECRET", ["8f3k-9qlm", "2hd8-77aa"]),
    ],
)
def test_one_word_can_name_several_numbers(text, kind, values):
    assert kinds(text) == [(kind, v) for v in values]


def test_an_amount_in_the_next_column_is_not_a_second_account():
    assert kinds("a/c no 50100234567891 | 125050 |") == [("BANK_ACCOUNT", "50100234567891")]


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("password: hunter2secret", "hunter2secret"),
        ("Password: Welcome(2024)", "Welcome(2024)"),
        ("Password: Admin[1]#9", "Admin[1]#9"),
        ("Password: O'Brien99", "O'Brien99"),
        ("Password: 'O'Brien99'", "O'Brien99"),
        ("password: a'b12345", "a'b12345"),
        ("Password: Ahmed", "Ahmed"),
        ("my password should be Shalini@9", "Shalini@9"),
        ("password Shannon99", "Shannon99"),
        ("password: 2024-asha", "2024-asha"),
        ("password=Welcome(2024)", "Welcome(2024)"),
        ("password: this.is.mine", "this.is.mine"),
        ("password: my_pass(2024)", "my_pass(2024)"),
        ("verification code: SHAK92", "SHAK92"),
        ("password: beijing", "beijing"),
        ("password is Ahmed", "Ahmed"),
        ("Password: Pass;word1", "Pass;word1"),
        ("Password: Asha,Kul,99", "Asha,Kul,99"),
        ("Password: sunshine, then log in", "sunshine"),
        ("(password: hunter2)", "hunter2"),
        ("Server=x;Password=hunter2;Database=y", "hunter2"),
        ("password=hunter2,user=asha", "hunter2"),
        ("Password for netbanking: Asha@123", "Asha@123"),
        ("password for the portal: hunter22", "hunter22"),
        ("password for example.org: hunter22", "hunter22"),
        ("Password :- Asha@123", "Asha@123"),
        ("Password (temporary): Welcome@123", "Welcome@123"),
        ("password changed to Summer2024!", "Summer2024!"),
        ("change my password to sunshine", "sunshine"),
        ("the password I use is hunter22", "hunter22"),
        ("password should be Asha@123", "Asha@123"),
        ("password2: hunter22", "hunter22"),
        ("<password>hunter22</password>", "hunter22"),
        ("<b>Password:</b> hunter22<br>", "hunter22"),
        ("<td>Password</td><td>hunter22</td>", "hunter22"),
        ("login: asha / hunter22", "hunter22"),
        ("username/password: asha99 / hunter22", "hunter22"),
        ("OTP for a transaction of Rs. 5000.00 at Amazon on card XX4821 is 482913. Do not share.", "482913"),
        ("Your OTP for Aadhaar (XX5678) is 482913", "482913"),
        ("482913 is your WhatsApp code", "482913"),
        ("Your WhatsApp code: 482-913", "482-913"),
        ("Your Uber code is 4821. Never share this code.", "4821"),
        ("482913 OTP hai", "482913"),
        ("verification code: A7K9Q2", "A7K9Q2"),
        ("OTP: 48 29 13", "48 29 13"),
        ("the code they sent me was 482913", "482913"),
        ("my password is sunshine.", "sunshine"),
        ("the password for the lease portal is hunter2", "hunter2"),
        ("change my password to hunter2secret", "hunter2secret"),
        ("login asha password hunter2secret", "hunter2secret"),
        ('log in with {"password": "correct horse battery"}', "correct horse battery"),
        ("DB_PASSWORD=hunter2", "hunter2"),
        ("mera password hunter2 hai", "hunter2"),
        ("पासवर्ड है hunter2", "hunter2"),
        ("--password hunter2", "hunter2"),
        ("postgres://asha:hunter2@db.example.com/x", "asha:hunter2@db.example.com"),
        ("OPENAI_API_KEY=Zx81mmQpLr", "Zx81mmQpLr"),
        ("API key: Zx81mmQpLr", "Zx81mmQpLr"),
        ("client_secret=Zx81mmQpLr&grant=x", "Zx81mmQpLr"),
        ("access token is Zx81mmQpLr", "Zx81mmQpLr"),
        ("Authorization: Bearer Zx81mmQpLrZx81mmQpLr", "Zx81mmQpLrZx81mmQpLr"),
        ("push with ghp_" + "a1B2" * 9, "ghp_" + "a1B2" * 9),
        ("OTP 482913", "482913"),
        ("482913 is your OTP", "482913"),
        ("Use 482 913 as your verification code", "482 913"),
        ("The OTP sent to your phone: 482913", "482913"),
        ("one-time code is 482913", "482913"),
        ("Your one-time code:\n\n482913\n\nDo not share it", "482913"),
        ("**Password:** hunter2", "hunter2"),
        ('{\\"password\\": \\"hunter2\\"}', "hunter2"),
        ('{"password": "hunter2', "hunter2"),
        ("| password | hunter2 |", "hunter2"),
        ("Your code is 482913", "482913"),
        ("mera ATM pin 4821 hai", "4821"),
        ("PIN: 4821", "4821"),
        ("PIN code 4821", "4821"),
        ("cvv 123", "123"),
        ("CVV number is 123", "123"),
    ],
)
def test_the_secret_goes_and_the_word_before_it_stays(text, secret):
    assert ("SECRET", secret) in kinds(text) and len(kinds(text)) <= 1 + ("asha99" in text)


@pytest.mark.parametrize(
    "command",
    [
        "curl -s -u asha:Hun7er-x9Q https://x.org", "curl --user asha:sunshine https://x.org",
        "sshpass -p Hun7er-x9Q ssh asha@x.org", "sshpass -p 'sun shine' ssh x", "mysql -u root -pHun7er-x9Q shop",
        "mysqldump -usunny -psunshine shop > a.sql", 'curl -u "asha:sun shine" https://x.org',
        "sshpass -p Hun7er$x9Q ssh x", """mysql -p'Hun7er"x9Q' shop""",
    ],
)  # fmt: skip
def test_a_password_typed_into_a_command_goes(command):
    kept = command
    for s in reversed(find(command)):
        kept = kept[: s.start] + kept[s.end :] if s.kind == "SECRET" else kept
    assert not [p for p in ("Hun7er", "x9Q", "shine") if p in kept]
    assert kept.startswith(("curl -", "sshpass -p", "mysql")) and len(command) - len(kept) <= 10


@pytest.mark.parametrize(
    "command",
    ["mkdir -p sunshine", "mysql -u root -p shop", "curl -u $USER:$PASS https://x.org", "cp -pR a b", "ssh -p 2222 x"],
)
def test_a_command_with_no_password_in_it_stays(command):
    assert find(command) == []


def test_an_iban_somebody_mistyped_goes_when_it_is_called_one():
    text = "IBAN: GB29 NWBK 6016 1331 9268 18 is mine"
    assert [(s.kind, text[s.start : s.end]) for s in find(text)] == [("IBAN", "GB29 NWBK 6016 1331 9268 18")]
    assert find("An IBAN GB29 that this bank gave you starts with the country") == []


def test_a_login_with_an_email_loses_its_password():
    for text in ("login: asha@example.org / hunter22", "asha@example.org:hunter22"):
        assert kinds(text) == [("EMAIL", "asha@example.org"), ("SECRET", "hunter22")]


PAGE = """
THIS AGREEMENT is made on 12 May 2024, or 12 MAY 2024 as amended, between the parties. In March 2024 I signed it.
Since 2019 a deposit is held; until 2020 I paid Rs 12500000 and ₹9876543210 in total, a rise of 99.95%.
Clause 14.2.3, pages 250-300, section 80C of the 1961 Act, Schedule 7, 10 or 12 May 2024, as 3 in 2020.
Invoice 9876543210 and order no. 7845129630 and Order #5500005555555559 are paid. Invoice 100045678912 is due.
The account was charged for invoice 100045678912 on 2024-03-31. The accounts for 2022 2023 2024 are filed.
Assessment years 2023-24, 2024-25 and 2024-2025. Form 16, Form 26AS, HSN code 998313, PIN 411001, PIN code 560001.
The bank account balance is 1500000000. On account of the delay the account closes on 31/03/2025 or 20250331.
ISO 9001:2015, ISO/IEC 27001:2022, NIST SP 800-53-2020, NIST SP 800-63B, RFC 2119, IS 10500:2012, IEEE 802.11.
Version 10.0.19045, 192.168.100.200, 1.2.3.4, v2.31.0, Python 3.12, CVE-2024-12345, build 20240331.
| Region | 450 620 1250 | 250 300 4500 | 65 70 75 80 85 | 2021 2022 2023 | 1 2 3 4 5 6 7 8 9 10 11 12 13 |
ISBN 978-3-16-148410-0. The change was +20 000 000 or +2500000 units, and it holds at 1735123456789 ms.
The password is required. Password: minimum 8 characters. The password must be reset. The password is stored hashed.
password=os.getenv("DB"), api_key=<your key>, token = ${TOKEN}, pad_token="[PAD]".
Password: Confirm password: Username: Asha has a user name. The HSN code is 998313, the postal code: 560001.
The pin is round, the secret is patience, pin 13 is ground, the token is valid for 3600 seconds.
The OTP is valid for 300 seconds. max_tokens: 2048, next_page_token: abc123def456, tokens: 150000.
A skill-based-assessment-tool and pk_customer_orders_history are names. The passport office opens at 10.
A driving licence is valid until 2031-05-12. A voter id costs nothing. A phone made in 2023-2024 costs 100000.
Serial number 6677889900 and reference no. 9988776655 are on the box; tax is 7845129630 rupees.
2024-04-01 12:30:45,123 INFO 20240401123045 done. A phone call on 2024-05-12 10:30, or 11 am 2025.
Passport applications rose to 12345678 in 2023. Voter turnout was 66.4 percent of 968821926 voters.
Form 49A needs a passport copy; the fee is Rs 1500. UAN is activated online. CPF contribution is 37%.
Order 234123412346 and invoice 4111 1111 1111 1111 are numbers of ours. SP 800-53-2020 and SP 500-83-2013 apply.
The password is about to expire. Forgot password? Click here. Reset password to continue. Password length: 12.
Password (min 8 characters): required. Password policy: 8-16 characters. Password for this account: see attached.
Change the password to something stronger. Set the password to expire after 90 days. Password > Reset.
login(user=user, password=password), password = getpass("Password: "), if password == confirm_password: return True
token = background.set(True); token = auth[7:].strip(); api_key=key; secret = Column(Text); password=args.password
password = config.get("db.password"); password: {{ vault_password }}, password: <your password>, PASSWORD=[REDACTED]
password: this.config.password, password: process.env.DB_PASS, token = secrets.token_urlsafe(24)
Password (required): 12-character minimum. The password sha256 is stored.
| password | string | yes | The user's password |
| password | varchar(255) | not null |
The secret to a long life is good food. The access key is rotated every 90 days. API key: see the dashboard.
OTP length: 6 digits, and the most is 100. OTP verification failed on 12-05-2024. The OTP is RFC 6238 compliant.
Your PIN code is 411001. Your postal code is 560001, your error code is 5023, your area code is 0221.
Pin 13 is ground. Pins 1024 to 2048 are used. The dress code: formal. Call 911 or 112. ph: 7.35-7.45
Login: https://example.com/page1 Sign in: see page 12/14. model id: openai/gpt-oss-120b, user: root/admin1 group
Name, Password, Age and other fields are stored, and tokens123, are not
"""


@pytest.mark.parametrize("line", PAGE.strip().splitlines())
def test_a_page_of_contracts_tax_and_technical_text_is_left_alone(line):
    assert kinds(line) == []


def test_overlaps_are_trimmed_so_nothing_found_is_left_showing():
    assert without_overlaps([Span(5, 10, "A"), Span(0, 7, "B"), Span(8, 14, "C"), Span(6, 9, "D")]) == [
        Span(0, 5, "B"),
        Span(5, 10, "A"),
        Span(10, 14, "C"),
    ]


@pytest.mark.parametrize(
    "piece",
    [
        "9 ",
        "a.",
        "1-",
        "sk-",
        "a@a.",
        "password is ",
        "AB12",
        "+44 ",
        "GB29 ",
        "(",
        "account ",
        "pin ",
        "otp ",
        "phone 1 ",
        "1 is my ",
        "token for ",
        "12 is as my the your ",
        "invoice ",
        "passport A",
        "password for x ",
        "password (a) ",
        'password "a ',
        "password=a&",
        "otp a.b ",
        "verification code: ",
        "login: a ",
        "curl ",
        "curl -u a",
        "a@a.a:",
        "501002345678, ",
        "account 501002345678 and ",
        "a|passport|",
        "name,passport\n",
        "passport A1234567 ",
    ],
)
def test_hostile_text_does_not_stall_it(piece):
    started = time.perf_counter()
    find(piece * (40_000 // len(piece)))
    assert time.perf_counter() - started < 2
