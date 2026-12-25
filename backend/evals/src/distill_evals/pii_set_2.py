# ruff: noqa: E501, S311
"""The second seeded set for the scrubber, written blind, because the first set's test half has been used.

Whoever wrote this had not seen the scrubber's rules, its tests or its list of known gaps, and nobody who works on the
scrubber should open this file before it has been scored. It shares no sentence and no name with the first set, and it
asks for more: phones abroad, passports, voter ids, licences, bank accounts, IBANs, social security numbers, home
addresses, passwords and one-time codes.

Nobody in here is real. Names are combined at random and ids are drawn at random, with valid check digits where the real
ones have them. Where a range is kept free for made-up numbers (example.com, the 555-01xx phones, the numbers the British,
German, French and Australian regulators set aside for films) it is used. The check digits are worked out here and not
with the scrubber's own code, so a mistake there cannot hide behind the same mistake here.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from distill_evals.pii_set import Snippet

APART = frozenset({"ADDRESS", "SECRET"})  # counted on lines of their own: the 95% bar was registered without them
FIRST_KINDS = frozenset("PERSON EMAIL PHONE AADHAAR PAN CARD UPI IFSC GSTIN VEHICLE".split())  # that bar's kinds
NAMED_EARLY = re.compile(r"[A-Z]{5} \d{4} [A-Z]")  # a report gave this spelling away before the run


def _pairs(text: str) -> tuple[tuple[str, str], ...]:
    return tuple((a, b) for a, b in (pair.split(":") for pair in text.split(", ")))


PEOPLE = [  # how often, men, women, surnames; every name in both scripts
    (
        3,
        _pairs(
            "Nitin:नितिन, Pankaj:पंकज, Abhishek:अभिषेक, Devendra:देवेंद्र, Alok:आलोक, Tarun:तरुण, Brijesh:बृजेश, Omprakash:ओमप्रकाश"
        ),
        _pairs("Shweta:श्वेता, Garima:गरिमा, Vandana:वंदना, Sushma:सुषमा, Neelam:नीलम, Kiran:किरण, Archana:अर्चना"),
        _pairs(
            "Srivastava:श्रीवास्तव, Tiwari:तिवारी, Saxena:सक्सेना, Mishra:मिश्रा, Agarwal:अग्रवाल, Yadav:यादव, Rathore:राठौड़, Bhatnagar:भटनागर, Gupta:गुप्ता"
        ),
    ),
    (
        2,
        _pairs("Nilesh:निलेश, Jignesh:जिग्नेश, Hitesh:हितेश, Sandeep:संदीप, Mangesh:मंगेश, Paresh:परेश"),
        _pairs("Ketaki:केतकी, Hetal:हेतल, Rupali:रूपाली, Sneha:स्नेहा, Falguni:फाल्गुनी, Ujwala:उज्ज्वला"),
        _pairs(
            "Gaikwad:गायकवाड़, Patil:पाटिल, Jadhav:जाधव, Trivedi:त्रिवेदी, Mehta:मेहता, Shinde:शिंदे, Solanki:सोलंकी, Chitnis:चिटनिस"
        ),
    ),
    (
        2,
        _pairs("Anirban:अनिर्बान, Debashish:देबाशीष, Subhankar:शुभंकर, Tapan:तपन, Partha:पार्थ"),
        _pairs("Moumita:मौमिता, Sharmistha:शर्मिष्ठा, Ipsita:इप्सिता, Barnali:बर्नाली, Paromita:पारोमिता"),
        _pairs(
            "Sengupta:सेनगुप्ता, Ghosh:घोष, Mohanty:मोहंती, Chakraborty:चक्रवर्ती, Bhattacharya:भट्टाचार्य, Behera:बेहरा, Mahapatra:महापात्र"
        ),
    ),
    (
        4,
        _pairs(
            "Karthik:कार्तिक, Venkatesh:वेंकटेश, Murugan:मुरुगन, Raghavendra:राघवेंद्र, Aravind:अरविंद, Srinivas:श्रीनिवास, Shivakumar:शिवकुमार, Unnikrishnan:उन्नीकृष्णन"
        ),
        _pairs(
            "Revathi:रेवती, Padmavathi:पद्मावती, Meenakshi:मीनाक्षी, Thenmozhi:तेनमोझी, Bhavani:भवानी, Sowmya:सौम्या, Chaithra:चैत्रा"
        ),
        _pairs(
            "Subramaniam:सुब्रमण्यम, Krishnamurthy:कृष्णमूर्ति, Naidu:नायडू, Gowda:गौड़ा, Hegde:हेगड़े, Shetty:शेट्टी, Nambiar:नांबियार, Rajagopalan:राजगोपालन, Kurup:कुरुप"
        ),
    ),
    (
        3,
        _pairs("Shoaib:शोएब, Nadeem:नदीम, Tariq:तारिक़, Haroon:हारून, Javed:जावेद, Mustafa:मुस्तफ़ा, Abdul Rahim:अब्दुल रहीम"),
        _pairs("Rukhsana:रुख़साना, Ayesha:आयशा, Mehnaz:मेहनाज़, Nazia:नाज़िया, Tabassum:तबस्सुम, Zeenat:ज़ीनत, Sadia:सादिया"),
        _pairs(
            "Siddiqui:सिद्दीक़ी, Qureshi:क़ुरैशी, Shaikh:शेख़, Farooqui:फ़ारूक़ी, Kazmi:काज़मी, Hussain:हुसैन, Ahmed:अहमद, Rizvi:रिज़वी"
        ),
    ),
    (
        2,
        _pairs("Lakhwinder:लखविंदर, Balwinder:बलविंदर, Kulwant:कुलवंत, Amarjit:अमरजीत, Jaswinder:जसविंदर, Paramvir:परमवीर"),
        _pairs(
            "Harleen Kaur:हरलीन कौर, Simran Kaur:सिमरन कौर, Ravneet Kaur:रवनीत कौर, Jasleen Kaur:जसलीन कौर, Parminder Kaur:परमिंदर कौर"
        ),
        _pairs("Dhillon:ढिल्लों, Grewal:ग्रेवाल, Sidhu:सिद्धू, Bajwa:बाजवा, Ahluwalia:अहलूवालिया, Cheema:चीमा, Sekhon:सेखों"),
    ),
    (
        2,
        _pairs("Savio:सैवियो, Mathew:मैथ्यू, Denzil:डेंज़िल, Philip:फ़िलिप, Jacob:जैकब, Melwyn:मेल्विन"),
        _pairs("Blessy:ब्लेसी, Annamma:अन्नम्मा, Sherin:शेरिन, Elizabeth:एलिज़ाबेथ, Lavina:लवीना, Jennifer:जेनिफ़र"),
        _pairs(
            "Pereira:परेरा, Rodrigues:रोड्रिग्स, Kurian:कुरियन, Varghese:वर्गीज़, Mascarenhas:मैस्करेन्हस, Chacko:चाको, Lobo:लोबो, Coelho:कोएल्हो"
        ),
    ),
    (
        2,
        _pairs("Lalrinpuia:लालरिनपुइया, Temjen:तेमजेन, Tomba:तोम्बा, Pranjal:प्रांजल, Banshan:बानशान, Dorjee:दोरजी"),
        _pairs(
            "Lalhmingliani:लालहमिंगलियानी, Junmoni:जूनमोनी, Linthoi:लिंथोई, Pema:पेमा, Daphisha:डाफिशा, Bendangla:बेंडांगला"
        ),
        _pairs(
            "Gogoi:गोगोई, Baruah:बरुआ, Sangma:संगमा, Lyngdoh:लिंगदोह, Jamir:जमीर, Hazarika:हज़ारिका, Laishram:लैश्राम, Lepcha:लेपचा"
        ),
    ),
    (
        2,
        _pairs("Gareth:गैरेथ, Oliver:ओलिवर, Stefan:स्टीफ़न, Connor:कॉनर, Henrik:हेनरिक"),
        _pairs("Charlotte:शार्लट, Ingrid:इंग्रिड, Hannah:हैना, Abigail:एबिगेल, Philippa:फ़िलिपा"),
        _pairs(
            "Whitfield:व्हिटफ़ील्ड, Novak:नोवाक, O'Connell:ओ'कॉनेल, Larsson:लार्सन, Kowalski:कोवाल्स्की, Fitzgerald:फ़िट्ज़गेराल्ड, Bennett:बेनेट"
        ),
    ),
]

DETAILS = {
    "en": [
        "Draft a polite reply to {name} about the delay in the Q3 audit.",
        "What did {name} agree to pay under {clause}?",
        "Is Dr. {surname} listed as a co-author on page {page}?",
        "Minutes taken by {name}; apologies received from {other}.",
        "Mr. {surname} has not returned the signed copy yet.",
        "Rewrite this reference for {woman}, she worked with us for {n} years as a site engineer.",
        "{first} says the {device} warranty ended on {date}, can you check the PDF?",
        "Who is {name} in this sale deed, the buyer or the witness?",
        "Adv. {name} filed the rejoinder on {date}.",
        "Smt. {woman} vs State: give me the facts in five lines.",
        "find every page where {name} is mentioned",
        "Prof. {surname} and {other} disagree on the sample size, explain why.",
        "Patient: {name}, ward {n}, admitted {date}, attending Dr. {other}",
        "Ring {phone} after 6 pm, ask for {first}.",
        "Forward the scanned copy to {email} and mark it urgent.",
        "Emergency contact: {name}, {phone}.",
        "My office line is {abroad} if the courier needs directions.",
        "Our overseas agent {name} picks up on {abroad}.",
        "WhatsApp me on {abroad}, I am travelling till {date}.",
        "Add {email} and {phone} to the header of my CV.",
        "Contact person {name} / {phone} / {email}",
        "Pull out all the phone numbers: {phone}, {phone}, {abroad}",
        "the landlord's mobile is {phone}, put it in the agreement",
        "From: {name} <{email}>",
        "CC {email}; BCC {email}.",
        "UID {aadhaar} is printed on the back, blur it before printing.",
        "Fill the form with Aadhaar {aadhaar} and leave the rest blank.",
        "Does {pan} match the name {name} on the tax certificate?",
        "Put these two side by side: Aadhaar {aadhaar}, PAN {pan}.",
        "e-KYC for {aadhaar} failed twice, what does error 300 mean?",
        "Nominee {other}, Aadhaar {aadhaar}, share 50%.",
        "Form 60 is not needed, the customer gave PAN {pan}.",
        "Permanent Account Number: {pan}",
        "Is {pan} the PAN of the deductor or the deductee in Form 16A?",
        "TDS was deducted against PAN {pan} for FY 2024-25.",
        "Passport No: {passport}, issued at {city}.",
        "my passport {passport} expires in {n} months, does the visa letter allow that?",
        "EPIC number {voter} is missing from the electoral roll PDF.",
        "Voter ID {voter}, polling booth {n}, {place}.",
        "Driving licence {licence} was suspended for {n} months, draft an appeal.",
        "DL No. {licence} valid till {date}",
        "Her social security number is {ssn}; which box on the W-9 does it go in?",
        "SSN {ssn}, filing status single, wages $48,200.",
        "W-2 copy B shows employee {name}, SSN {ssn}.",
        "Put vehicle no. {vehicle} in the parking request for Tower C.",
        "Challan issued to {vehicle} for {small}, is the section quoted correct?",
        "RC transfer of {vehicle} from {name} to {other} is pending since {date}.",
        "Credit the salary to a/c no. {account}, IFSC {ifsc}.",
        "Account number {account} was closed by the branch without notice.",
        "NEFT details: {name}, A/C {account}, {ifsc}, {place} branch.",
        "Refund {small} to {upi} please.",
        "The QR on the invoice points to {upi}, not to {company}.",
        "GSTIN {gstin} does not appear on the e-way bill.",
        "Raise the bill on {company}, GST No. {gstin}, HSN 8471.",
        "Wire the deposit to IBAN {iban} by {date}.",
        "Bank details of the hotel are IBAN: {iban}, amount EUR 2,300",
        "{card} expiring 08/27 was used for the hotel booking.",
        "Dispute: {small} taken from my card {card} on {date}.",
        "Card number {card}, name on card {name}.",
        "credit card {card} statement, list every charge above {small}",
        "Autopay is set on {card}, does the plan let me change it?",
        "Remit {amount} to {name}, IBAN {iban}.",
        "The payroll file lists {ssn} as the social security number, mask it.",
        "The PDF opens with the password {password}",
        "The locker PIN is {pin}, where does the agreement say who may open it?",
        "wifi password on page {page} says {password}, does that still work?",
        "Deliver to {address}.",
        "The lease says the premises are at {address}.",
        "Correspondence address: {address}",
        "Change the address on the bank form to {address}",
        "I am {name}, the tenant. The owner has not returned my deposit of {small}. Please write a notice to {other}.",
        "Dear Sir, I lost my passport on {date}. The number was {passport}. Kindly issue a duplicate. Regards, {name}",
        "Thank you for shopping with {shop}. Your parcel {order} has left our {place} hub. The rider will use {phone}.",
        "{woman} joined on {date} at a salary of {amount}. Her PAN is {pan}. Is the offer letter consistent with this?",
        "Please find my details below. Name: {name}. Aadhaar: {aadhaar}. Mobile: {phone}.",
        "Your one-time password is {otp}. Do not share it with anyone. It expires in {n} minutes.",
        "We met {name} at the {place} office. {first} asked for the {certificate} certificate. Can you draft the follow-up?",
        "I moved last month. My new address is {address}. Update the letterhead and keep the rest.",
        "The claim was rejected twice. Policy holder is {name}, contact {phone}. Quote {clause} in the reply.",
        "This is a reminder from {shop}. Card {card} will be charged {small} on {date}. Write to {email} to cancel.",
        "Kindly credit my pension to the new account. A/c {account}, IFSC {ifsc}. I have attached a cancelled cheque.",
        "Login for the tender portal is {email}. Password: {password}. Download the corrigendum and summarise it.",
        "Dear {first}, your rent of {small} is overdue. Send it to {upi} before {date}. Ignore this if already paid.",
        "The accident happened near {place}. The other car was {vehicle}. Its driver, {man}, admitted he was on the phone.",
        "My sister {woman} lives abroad. Her number is {abroad}. Does this sponsorship letter need her signature?",
        "Our supplier changed banks. The new IBAN is {iban}. Compare it with the one on page {page}.",
        "I, {name}, resign with effect from {date}. My notice period is {n} weeks. Please make this sound warmer.",
        "Shri {man} expired on {date}. The nominee is {other}. Which form do we submit to {company}?",
        "The witness statement is 14 pages. {name} contradicts {other} on the time of the call. List the differences.",
        "KYC is pending for {name}. We have voter ID {voter} and licence {licence}. Is that enough under the RBI circular?",
        "Hi team, {name} here. I can't open the {product} manual. Send it to {email} instead.",
        "Vendor registration: GSTIN {gstin}. Contact {name}. Phone {phone}.",
        "I filed my US return from {city}. They wrote my SSN as {ssn}. Two digits are swapped, what do I do?",
        "Cheque 004512 bounced on {date}. It was drawn by {name} on account {account}. Prepare a notice under Section 138.",
        "Invoice {order} is addressed to {name}. The delivery address is {address}. Check that both match the PO.",
        "Respected Madam, my ward {name} was absent on {date}. The school may ring me on {phone}. Please excuse the leave.",
        "Booking confirmed at {place}. Guest: {name}. ID proof: Aadhaar {aadhaar}.",
        "The bank blocked {card} this morning. I did not make the payment of {small}. Draft the dispute letter.",
        "We are adding a joint holder. Her name is {woman}, PAN {pan} and Aadhaar {aadhaar}. Which annexure applies?",
        "The hotel kept a copy of my Aadhaar. The number is {aadhaar}. Can I ask them to delete it?",
        "Two PANs were issued to me by mistake. I want to surrender {pan}. Write the letter to the assessing officer.",
        "Sharing my login so you can see the error. User {email}, password {password}. Page {page} never loads.",
        "Please treat this as final. Regards,\n{name}\nSenior Accountant, {company}\n{phone}",
    ],
    "hinglish": [
        "{name} ka offer letter short mein samjhao",
        "ye {name} kaun hai jiska naam agreement mein hai",
        "{man} bhai ne kaha tha {date} tak paisa aa jayega",
        "Mummy ka number {phone} daal do form mein",
        "{phone} pe whatsapp kar dena jab pdf ready ho",
        "papa ka aadhar {aadhaar} galat print hua hai",
        "Aadhaar {aadhaar} aur PAN {pan} link hai ya nahi, kaise dekhu",
        "mera pan {pan} hai, form 16 mein dusra likha hai",
        "{aadhaar} ye aadhaar kisi aur ka nikla",
        "pan number {pan} daal diya, ab kya bharna hai",
        "pan {pan} aur naam {name}, dono match karte hain?",
        "{card} wala card band karna hai, application likho",
        "{upi} sahi upi id hai na? {small} bhejne hain",
        "khata number {account} mein salary nahi aayi",
        "ifsc {ifsc} kis branch ka hai",
        "{email} pe resume bhej diya kya",
        "gaadi number {vehicle} ka challan kyun kata",
        "voter card {voter} mein {name} ki spelling theek karwani hai",
        "passport number {passport} daal ke visa form bhar do",
        "licence {licence} expire ho gaya, renewal letter likh do",
        "{card} se {small} kat gaye, bank ko kya likhu",
        "OTP {otp} aaya hai, kisko dena hai?",
        "file ka password {password} hai, khol ke summary do",
        "ghar ka pata {address} hai, letter mein daal do",
        "videsh wale chacha ka number {abroad} hai",
        "gst number {gstin} bill pe galat chhapa hai",
        "Dubai wali company ko IBAN {iban} pe {amount} bhejna hai, covering letter likh do",
        "Papa US mein kaam karte the. {ssn} unka social security number hai. Pension form mein kahan likhna hai?",
        "Dr. {surname} ki report mein sugar kitna likha hai",
        "{woman} didi ko {email} pe mail kar do ki meeting {date} ko hai",
        "{name} aur {other} dono ke sign chahiye page {page} pe",
        "HR wali {woman} ne bola notice period {n} mahine ka hai",
        "Namaste, main {man} {place} se. Mera parcel {order} abhi tak nahi aaya. {phone} pe call kar lena.",
        "Meri behen {woman} ka admission hai. Fees {small} hai. Scholarship wali application likh do na.",
        "Kiraya {small} tha. {name} ne {upi} pe aadha hi bheja. Baaki ke liye message likho.",
        "Bank wale keh rahe hain KYC adhura hai. Account {account} hai aur aadhaar {aadhaar}. Kya jawab du?",
        "Naya pata likh lo. {address}. Purana wala hata do.",
        "Sir, {name} hoon. Aaj chhutti chahiye. Boss ke liye mail bana do.",
        "Login {email} hai. Password {password} hai. Dekho salary slip dikh rahi hai kya.",
        "Accident {place} ke paas hua tha. Saamne wali gaadi {vehicle} thi. FIR ka draft bana do.",
        "Dukaan {name} ke naam pe hai. GSTIN {gstin} hai. Kya {company} ko bill bana sakte hain?",
        "Credit card {card} hai mera. Is mahine {small} extra kata. Dispute ka mail likh do.",
        "Aadhaar {aadhaar} se kisi ne sim le liya. Mujhe pata bhi nahi tha. Police complaint likh do.",
        "{name} ji ko bata dena file ready hai. Number hai {phone}. Shaam ko call karein.",
        "paisa galat khate mein chala gaya. account {account}, ifsc {ifsc}. complaint likho bank ko.",
    ],
    "hi": [
        "कृपया {name} के आवेदन का उत्तर तैयार करें।",
        "{name} और {other} के बीच हुआ समझौता किस तारीख का है?",
        "डॉ. {surname} की रिपोर्ट सरल भाषा में समझाइए।",
        "श्रीमती {woman} का पेंशन पत्र पृष्ठ {page} पर है।",
        "श्री {man} को {amount} का भुगतान बाकी है।",
        "संपर्क सूत्र: {phone}",
        "पिताजी का मोबाइल {phone} है, इसे फ़ॉर्म में भर दीजिए।",
        "आधार क्रमांक {aadhaar} में जन्मतिथि गलत छपी है।",
        "क्या पैन {pan} और आधार {aadhaar} आपस में जुड़े हैं?",
        "पैन संख्या {pan} से रिटर्न भरा गया है।",
        "पहचान के लिए आधार {aadhaar} दिया गया।",
        "{card} वाला क्रेडिट कार्ड बंद करवाना है।",
        "मतदाता पहचान पत्र {voter} में पता बदलवाना है।",
        "पासपोर्ट संख्या {passport} की वैधता कब तक है?",
        "ड्राइविंग लाइसेंस {licence} का नवीनीकरण करवाना है।",
        "खाता संख्या {account} में पेंशन नहीं आई।",
        "आईएफ़एससी कोड {ifsc} किस शाखा का है?",
        "दान की राशि {upi} पर भेजी जा सकती है।",
        "गाड़ी नंबर {vehicle} का चालान {small} का है।",
        "दुकान का जीएसटी नंबर {gstin} बिल पर नहीं है।",
        "सारांश {email} पर भेज दें।",
        "कार्ड {card} से दो बार पैसे कटे हैं।",
        "निवासी: {address}",
        "विदेश में रहने वाले बेटे का नंबर {abroad} है।",
        "आपका ओटीपी {otp} है।",
        "क्या {name} ने पृष्ठ {page} पर हस्ताक्षर किए हैं?",
        "वसीयत में {name} को क्या मिला और {other} को क्या?",
        "{name} की ओर से {other} को भेजे गए नोटिस का सार लिखिए।",
        "मेरे पड़ोसी {man} ने दीवार तोड़ दी। {other} इसके गवाह हैं। थाने के लिए शिकायत लिखिए।",
        "विदेश से पैसा आईबीएएन {iban} पर आएगा, बैंक के लिए पत्र लिखिए।",
        "बेटी अमेरिका में पढ़ती है। उसका सोशल सिक्योरिटी नंबर {ssn} है। कर फ़ॉर्म में इसे कहाँ भरें?",
        "गवाह {name} ने {date} को बयान दिया।",
        "महोदय, मेरा राशन कार्ड खो गया है। मेरा नाम {name} है। कृपया नया कार्ड जारी करें।",
        "मैं {woman}, {place} की निवासी हूँ। मेरी पेंशन तीन महीने से रुकी है। शिकायत पत्र लिख दीजिए।",
        "बिजली का बिल {small} आया है। मीटर {name} के नाम पर है। मोबाइल {phone} पर सूचना दें।",
        "हमारा नया पता लिख लीजिए। {address}। पुराना पता हटा दें।",
        "किरायेदार {man} ने मकान खाली नहीं किया। बकाया {small} है। {clause} के अनुसार नोटिस बनाइए।",
        "फ़ाइल पर पासवर्ड लगा है। पासवर्ड {password} है। खोलकर सार बता दीजिए।",
        "प्रिय {first}, आपकी किस्त {date} को देय है। राशि {upi} पर जमा करें। धन्यवाद।",
        "ज़मीन के कागज़ {name} के नाम पर हैं। खरीदार {other} हैं। क्या विक्रय पत्र सही है?",
        "बैंक ने केवाईसी माँगा है। खाता {account} है और आधार {aadhaar}। मुझे क्या जवाब देना चाहिए?",
        "आयकर का नोटिस आया है। उसमें पैन {pan} लिखा है। जवाब कैसे दूँ?",
        "मेरा डेबिट कार्ड चोरी हो गया। उसका नंबर {card} है। बैंक के लिए पत्र लिखिए।",
        "मेरा बेटा {man} बीमार है। वह {date} से स्कूल नहीं जाएगा। छुट्टी की अर्ज़ी लिख दीजिए।",
    ],
}
PLAIN = {
    "en": [
        "Does {certificate} require a risk register?",
        "Compare the margins of {company} with its peers for FY 2023-24.",
        "Which costs less over {n} years, buying the {device} or renting one?",
        "What is the penalty in {clause} if we cancel before {date}?",
        "{order} lists {n} items but the packing slip shows 14.",
        "Total payable {amount}, round it to the nearest hundred.",
        "Convert the table on page {page} to CSV.",
        "Is {city} covered under the Smart Cities Mission?",
        "Explain the Consumer Protection Act, 2019 in simple words.",
        "Flight 6E 2134 from {city} departs at 18:45 from Gate 22B.",
        "The {company} annual report, page {page}, reports a profit of {crore}.",
        "Model WH-1000XM5, serial S01-7719203, bought on {date}.",
        "Rule 36(4) of the CGST Rules, 2017: what changed?",
        "How many working days from {date} to the end of that month?",
        "Summarise chapter {n}, pages {page} to 214.",
        "Meet in Conference Hall B at 10:30, agenda item {n}.",
        "Is Nifty 50 at 24,350 above the target on page {page}?",
        "The NPV at 11.5% comes to {amount}. Is that right?",
        "We use {sheets} at work. It crashes when the file has more than 65,536 rows. Is there a limit?",
        "The tender closes on {date}. EMD is {amount}. Which documents are mandatory under {clause}?",
        "{company} opened an office in {city}. The board approved {crore} for it. Put this in one line.",
        "Steel grade Fe 500D was used. The drawing on page {page} calls for Fe 550. Does IS 1786:2008 allow the change?",
        "My parcel {order} is stuck in {place}. It has been {n} days. Write a complaint to {shop}.",
        "Read {clause} and the footnote on page {page}. Do they contradict each other?",
    ],
    "hinglish": [
        "{standard} ka matlab kya hota hai simple mein",
        "{clause} mein kya likha hai, thoda samjhao",
        "{product} ka manual hindi mein milega?",
        "page {page} wali table galat lag rahi hai",
        "{company} ka quarterly result kaisa raha",
        "{amount} pe 12 percent byaj {n} saal ka kitna hoga",
        "order {order} kab tak {place} pahunchega",
        "{date} ko chhutti hai kya, calendar pdf dekh ke batao",
        "Form 26AS aur AIS mein farak kya hai",
        "JEE Main 2026 ka syllabus NCERT Class 12 se kitna alag hai?",
        "{city} mein stamp duty kitni hai. Registry {amount} ki hai. Total batao.",
        "Tender {date} ko khulega. EMD {amount} hai. {clause} ke hisaab se refund milega kya?",
        "{device} liya tha {date} ko. Warranty {n} mahine ki thi. Claim ka letter likho company ko.",
    ],
    "hi": [
        "{certificate} प्रमाणपत्र के लिए क्या करना होगा?",
        "पृष्ठ {page} की तालिका का योग {amount} है या नहीं?",
        "{city} में स्टांप शुल्क कितना है?",
        "{clause} का अर्थ सरल हिंदी में बताइए।",
        "सूचना का अधिकार अधिनियम, 2005 की मुख्य बातें लिखिए।",
        "{company} का मुनाफ़ा पिछले साल से कितना बढ़ा?",
        "गाड़ी संख्या 22436 {city} कब पहुँचती है?",
        "ऑर्डर {order} अब तक नहीं पहुँचा।",
        "निविदा {date} को खुलेगी। बयाना राशि {amount} है। ज़रूरी दस्तावेज़ कौन से हैं?",
        "कक्षा 10 की किताब का अध्याय {n} पढ़ा। प्रश्न 4 समझ नहीं आया। हल समझाइए।",
        "{device} की वारंटी {n} महीने की है। इसे {date} को खरीदा था। क्या यह अब भी मान्य है?",
    ],
}

KINDS = {
    **dict.fromkeys(("name", "woman", "man", "first", "surname", "other"), "PERSON"),
    **dict.fromkeys(("password", "otp", "pin"), "SECRET"),
    **{kind: kind.upper() for kind in "phone email aadhaar pan passport licence account ifsc upi".split()},
    **{kind: kind.upper() for kind in "gstin iban ssn card vehicle address".split()},
    "voter": "VOTER_ID",
    "abroad": "PHONE_ABROAD",
}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SERIES = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # number plates leave out I and O, which look like 1 and 0
DIGITS = "0123456789"
STATES = "GJ RJ UP WB KL AP TS HR PB AS OD MH".split()
NATIVE_DIGITS = str.maketrans(DIGITS, "०१२३४५६७८९")
NATIVE = {"phone", "aadhaar", "account", "address", "amount", "small", "date", "page", "n"}

CERTIFICATES = "ISO 27001;ISO 9001:2015;ISO 14001;SOC 2;PCI DSS 4.0".split(";")
STANDARDS = [*CERTIFICATES, *"IS 456:2000;IEC 62304;IEEE 802.11ax;RFC 9110;Ind AS 116".split(";")]
DEVICES = "Galaxy S24;ThinkPad E14;XPS 13;WagonR VXi;Redmi Note 13;Kindle Paperwhite".split(";")
SHEETS = "Excel 2019;Tally Prime 4;LibreOffice 7.6;Google Sheets".split(";")
SHOPS = "Croma;Flipkart;Decathlon;Reliance Digital;Myntra".split(";")
COMPANIES = {
    "en": "Tata Motors;Infosys;Larsen & Toubro;Godrej Properties;Bajaj Finserv;Asian Paints;Ashok Leyland;Marico;Siemens;Deloitte India".split(
        ";"
    ),
    "hi": "टाटा मोटर्स;इंफोसिस;एशियन पेंट्स;अशोक लेलैंड;भारतीय स्टेट बैंक;कोल इंडिया;Bajaj Finserv".split(";"),
}
CITIES = {  # each with an airport, a railway station and a passport office
    "en": "Nagpur;Coimbatore;Visakhapatnam;Ranchi;Udaipur;Madurai".split(";"),
    "hi": "नागपुर;कोयंबटूर;विशाखापत्तनम;राँची;उदयपुर;मदुरै".split(";"),
}
PLACES = {
    "en": CITIES["en"]
    + "Nehru Place;Rajiv Chowk;Jaisalmer;Bandra Kurla Complex;Shillong;Sarojini Nagar;Siliguri".split(";"),
    "hi": CITIES["hi"] + "नेहरू प्लेस;राजीव चौक;जैसलमेर;शिलांग;सरोजिनी नगर;सिलीगुड़ी".split(";"),
}
MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "hi": "जनवरी फ़रवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split(),
}
BUILDINGS = "Sai Krupa Apartments;Green Meadows;Shivam Heights;Lotus Enclave;Silver Oak Residency;Om Sadan;Palm Grove Towers".split(
    ";"
)
AREAS = [
    area.split("/")
    for area in "Kothrud/Pune/411;Lajpat Nagar/New Delhi/110;Indiranagar/Bengaluru/560;Salt Lake/Kolkata/700;Adyar/Chennai/600;Gomti Nagar/Lucknow/226;Vaishali Nagar/Jaipur/302;Kakkanad/Kochi/682;Banjara Hills/Hyderabad/500;Beltola/Guwahati/781;Andheri East/Mumbai/400".split(
        ";"
    )
]
AREAS_HI = [
    area.split("/")
    for area in "शास्त्री नगर/मेरठ/250;कंकड़बाग/पटना/800;गोमती नगर/लखनऊ/226;अरेरा कॉलोनी/भोपाल/462;लंका/वाराणसी/221;मालवीय नगर/जयपुर/302".split(
        ";"
    )
]
VILLAGES = "Rampura/Kapurthala/Punjab/144;Belgaon Khurd/Nashik/Maharashtra/422;Tirur/Malappuram/Kerala/676;Barpali/Bargarh/Odisha/768".split(
    ";"
)
VILLAGES_HI = "रामपुर कलाँ/सीतापुर/261;बड़ागाँव/झाँसी/284;सोनबरसा/सीतामढ़ी/843".split(";")
STREETS_ABROAD = [
    "{n} Ashgrove Close, Leeds LS8 2QT",
    "{n} Birchwood Lane, Apt 3C, Austin, TX 78701",
    "Apartment {n}, Marina Pearl Tower, Dubai Marina, Dubai",
    "Blk {n} Tampines Street 81, #07-112, Singapore 520812",
]


@dataclass(frozen=True, slots=True)
class Person:
    first: tuple[str, str]
    last: tuple[str, str]


def _turn(a: int, b: int) -> int:
    """One step in the group of ten turns and flips that the Aadhaar check digit is built on."""
    if a < 5:
        return (a + b) % 5 + (5 if b >= 5 else 0)
    return (a - b) % 5 + (0 if b >= 5 else 5)


def aadhaar_ok(number: str) -> bool:
    left = 0
    for i, c in enumerate(reversed(number)):
        digit = int(c)
        for _ in range(i % 8):
            digit = int("1576283094"[digit])
        left = _turn(left, digit)
    return left == 0


def card_ok(number: str) -> bool:
    return sum(sum(divmod(int(c) * (1 + i % 2), 10)) for i, c in enumerate(reversed(number))) % 10 == 0


def iban_ok(iban: str) -> bool:
    return int("".join(str(int(c, 36)) for c in iban[4:] + iban[:4])) % 97 == 1


def gstin_ok(gstin: str) -> bool:
    return sum(sum(divmod(int(c, 36) * (1 + i % 2), 36)) for i, c in enumerate(gstin)) % 36 == 0


def _pick(r: random.Random, alphabet: str, n: int) -> str:
    return "".join(r.choice(alphabet) for _ in range(n))


def _digits(r: random.Random, n: int) -> str:
    return _pick(r, DIGITS, n)


def _closed(body: str, ok: Callable[[str], bool], alphabet: str = DIGITS) -> str:
    return body + next(c for c in alphabet if ok(body + c))


def _split(text: str, sizes: tuple[int, ...], gap: str) -> str:
    parts, at = [], 0
    for size in sizes:
        parts.append(text[at : at + size])
        at += size
    return gap.join(parts)


def _fours(text: str, gap: str) -> str:
    return gap.join(text[i : i + 4] for i in range(0, len(text), 4))


def _person(r: random.Random, women: bool) -> Person:
    _, men, ladies, last = r.choices(PEOPLE, [group[0] for group in PEOPLE])[0]
    return Person(r.choice(ladies if women else men), r.choice(last))


def _name(r: random.Random, person: Person, hindi: bool) -> str:
    first, last = person.first[hindi], person.last[hindi]
    a, b = r.sample("आर. के. एस. पी. एम. वी.".split() if hindi else "R. K. S. P. M. V.".split(), 2)
    shapes = [f"{first} {last}", first, f"{a} {last}", f"{a} {b} {last}", f"{a}{b} {last}", f"{first} {a} {last}"]
    return r.choices([*shapes, f"{a} {first}"], [50, 14, 10, 8, 4, 6, 5])[0]


def _handles(person: Person) -> tuple[str, str]:
    return person.first[0].split()[0].lower(), "".join(c for c in person.last[0].lower() if c.isalpha())


def _email(r: random.Random, person: Person) -> str:
    first, last = _handles(person)
    shapes = [f"{first}.{last}", f"{first}{last}", f"{first}_{last}", f"{first[0]}{last}", f"{last}.{first}"]
    local = r.choice([*shapes, f"{first}{r.randint(1, 99)}", f"{first}-{last}{r.randint(1, 99)}", f"{first}+bills"])
    if r.random() < 0.08:
        local = local.title()
    hosts = ["example.com", "example.com", "example.org", "example.net", "mail.example.com", "corp.example.org"]
    return f"{local}@{r.choice(hosts)}"


def _upi(r: random.Random, person: Person) -> str:
    first, last = _handles(person)
    names = [f"{first}.{last}", f"{first}{r.randint(1, 999)}", f"{first}-{last}", f"{last}.{r.randint(1960, 2004)}"]
    local = r.choice([*names, r.choice("6789") + _digits(r, 9), f"paytmqr{_digits(r, 10)}"])
    return f"{local}@{r.choice('okicici axl apl ptyes ptsbi pthdfc kotak icici ybl okaxis sbi yesg'.split())}"


def _pan(r: random.Random, person: Person) -> str:
    pan = _pick(r, LETTERS, 3) + "P" + person.last[0][0] + _digits(r, 4) + r.choice(LETTERS)
    chance = r.random()
    if chance < 0.05:
        return _split(pan, (5, 4, 1), " ")
    return pan.lower() if chance < 0.2 else pan


def _phone(r: random.Random) -> str:
    if r.random() < 0.12:
        code = r.choice("022 080 011 040 0484 0731".split())
        rest = "2" + _digits(r, 10 - len(code))
        near, far = rest[:-4], rest[-4:]
        return r.choice(
            [f"{code}-{rest}", f"({code}) {near} {far}", f"+91 {code[1:]} {near} {far}", f"{code} {near} {far}"]
        )
    number = r.choice("6789") + _digits(r, 9)
    shapes = [(10,), (5, 5), (3, 3, 4), (4, 3, 3), (4, 6), (2, 4, 4), (2, 2, 2, 2, 2)]
    sizes = r.choices(shapes, [30, 30, 14, 8, 6, 6, 6])[0]
    body = _split(number, sizes, r.choice("     ----."))
    fronts = ["", "+91 ", "+91-", "+91", "0", "0091 ", "(+91) ", "91 ", "+91 (0) "]
    front = r.choices(fronts, [36, 20, 10, 10, 8, 4, 4, 4, 4])[0]
    if (front == "+91" and len(sizes) > 1) or (front == "0" and len(sizes) == 5):
        front = "+91 "  # nobody glues the code to a number in groups, or puts a 0 before pairs
    return front + body


def _abroad(r: random.Random) -> str:
    """Numbers kept free for films and examples where a country has them; random ones for the Gulf, Singapore and Nepal."""
    us, line = r.choice("212 415 646 312 416 713".split()), f"01{_digits(r, 2)}"
    uk, london = f"900{_digits(r, 3)}", f"0{_digits(r, 3)}"
    gulf, asia = r.choice("50 52 55 56".split()), r.choice("89") + _digits(r, 7)
    three, four = _digits(r, 3), _digits(r, 4)
    countries = [
        [
            f"+1 ({us}) 555-{line}",
            f"+1-{us}-555-{line}",
            f"({us}) 555-{line}",
            f"+1 {us} 555 {line}",
            f"{us}.555.{line}",
        ],
        [f"+44 7700 {uk}", f"07700 {uk[:3]} {uk[3:]}", f"+44 (0)20 7946 {london}", f"+44-20-7946-{london}"],
        [
            f"+971 {gulf} {three} {four}",
            f"+971-{gulf}-{three}-{four}",
            f"00971 {gulf} {three}{four}",
            f"+971{gulf}{three}{four}",
        ],
        [f"+65 {asia[:4]} {asia[4:]}", f"+65-{asia[:4]}-{asia[4:]}", f"(+65) {asia}", f"+65{asia}"],
        [f"+61 2 5550 {four}", f"(02) 5550 {four}"],
        [f"+49 30 23125 {three}", f"+33 6 39 98 {four[:2]} {four[2:]}"],
        [f"+966 {gulf} {three} {four}", f"+977 98{gulf[1]}{four[0]}-{three}{three}"],
    ]
    return r.choice(r.choices(countries, [5, 4, 5, 3, 1, 1, 1])[0])


def _aadhaar(r: random.Random) -> str:
    number = _closed(r.choice("23456789") + _digits(r, 10), aadhaar_ok)
    return r.choices([number, _fours(number, " "), _fours(number, "-")], [3, 5, 2])[0]


def _card(r: random.Random) -> str:
    if r.random() < 0.12:
        amex = _closed(r.choice(["34", "37"]) + _digits(r, 12), card_ok)
        return r.choice([amex, _split(amex, (4, 6, 5), " ")])
    front = r.choice(
        ["4" + _digits(r, 5), "5" + r.choice("12345") + _digits(r, 4), "60" + _digits(r, 4), "652" + _digits(r, 3)]
    )
    number = _closed(front + _digits(r, 9), card_ok)
    return r.choices([number, _fours(number, " "), _fours(number, "-")], [3, 5, 2])[0]


def _iban(r: random.Random) -> str:
    country, body = r.choice(
        [
            ("AE", "0" + _digits(r, 18)),
            ("GB", r.choice(["NWBK", "BARC", "LOYD"]) + _digits(r, 14)),
            ("DE", _digits(r, 18)),
            ("SA", _digits(r, 20)),
        ]
    )
    iban = next(whole for n in range(2, 99) if iban_ok(whole := f"{country}{n:02d}{body}"))
    return iban if r.random() < 0.5 else _fours(iban, " ")


def _gstin(r: random.Random) -> str:
    holder = _pick(r, LETTERS, 3) + r.choice("PPCF") + r.choice(LETTERS) + _digits(r, 4) + r.choice(LETTERS)
    return _closed(f"{r.randint(1, 37):02d}{holder}1Z", gstin_ok, DIGITS + LETTERS)


def _ssn(r: random.Random) -> str:
    """Shaped like an issued number: the ranges never issued are ones a careful finder is right to pass over."""
    number = f"{r.randint(100, 665)}{r.randint(10, 99)}{r.randint(1000, 9999)}"
    return _split(number, (3, 2, 4), r.choices(["-", " ", ""], [7, 2, 1])[0])


def _passport(r: random.Random) -> str:
    number = r.choice("JKLMNPRSTUVWZ") + r.choice("123456789") + _digits(r, 6)
    abroad = r.choice([r.choice("456") + _digits(r, 8), "A" + _digits(r, 8)])
    return r.choices([number, f"{number[0]} {number[1:]}", abroad], [75, 10, 15])[0]


def _voter(r: random.Random) -> str:
    return _pick(r, LETTERS, 3) + r.choice(["", "", "", "", " "]) + _digits(r, 7)


def _licence(r: random.Random) -> str:
    office, rest = f"{r.randint(1, 60):02d}", f"{r.randint(1998, 2023)}{_digits(r, 7)}"
    state = r.choice(STATES)
    return r.choice(
        [f"{state}{office} {rest}", f"{state}{office}{rest}", f"{state}-{office}{rest}", f"{state}-{office}-{rest}"]
    )


def _vehicle(r: random.Random) -> str:
    gap = r.choice(["", " ", "-"])
    plain = [r.choice(STATES), f"{r.randint(1, 60):02d}", _pick(r, SERIES, r.choice([1, 2, 2, 2])), _digits(r, 4)]
    delhi = ["DL", f"{r.randint(1, 9)}C", _pick(r, SERIES, 2), _digits(r, 4)]
    bharat = [str(r.randint(21, 26)), "BH", _digits(r, 4), _pick(r, SERIES, 2)]
    plate = gap.join(r.choices([plain, delhi, bharat], [8, 1, 1])[0])
    return plate.lower() if r.random() < 0.15 else plate


def _account(r: random.Random) -> str:
    number = r.choice("123456789") + _digits(r, r.choice([10, 11, 13, 14, 15]))
    return _fours(number, " ") if r.random() < 0.1 else number


def _ifsc(r: random.Random) -> str:
    bank = r.choice("PUNB KKBK BARB CNRB IDIB YESB FDRL UBIN KARB".split())
    code = f"{bank}0{_digits(r, 6)}" if bank != "BARB" else f"BARB0{r.choice(['KORAMA', 'DADARX', 'VJRAJK'])}"
    return code.lower() if r.random() < 0.1 else code


def _password(r: random.Random) -> str:
    word = r.choice("Monsoon Mango Cricket Falcon Jalebi Saffron Thunder Biryani".split())
    jumble = (
        f"{r.choice(LETTERS)}{_pick(r, LETTERS.lower() + DIGITS + '@#$%&*!', 7)}{r.choice(DIGITS)}{r.choice(LETTERS)}"
    )
    return r.choice(
        [f"{word}@{r.randint(2015, 2026)}", f"{word.lower()}{r.randint(10, 999)}#", f"{word}_{_digits(r, 3)}", jumble]
    )


def _otp(r: random.Random) -> str:
    code = _digits(r, 6)
    return r.choices([code, code[:4], f"{code[:3]} {code[3:]}"], [7, 2, 1])[0]


def _address(r: random.Random, language: str) -> str:
    n, m = r.randint(2, 480), r.randint(1, 19)
    if language == "hi":
        area, city, pin = r.choice(AREAS_HI)
        village, district, code = r.choice(VILLAGES_HI).split("/")
        tail = f"{r.randint(1, 99):03d}"
        return r.choice(
            [
                f"मकान नं. {n}, गली नं. {m}, {area}, {city} - {pin}{tail}",
                f"{n}/{m}, {area}, {city} {pin}{tail}",
                f"ग्राम {village}, पोस्ट {village}, ज़िला {district} {code}{tail}",
            ]
        )
    if r.random() < 0.12:
        return r.choice(STREETS_ABROAD).format(n=n)
    area, city, pin = r.choice(AREAS)
    building, tail = r.choice(BUILDINGS), f"{r.randint(1, 99):03d}"
    village, district, state, code = r.choice(VILLAGES).split("/")
    parts = r.choice(
        [
            [f"Flat {n}", building, area, f"{city} {pin}{tail}"],
            [f"H.No. {n}/{m}", f"Street {m}", area, f"{city} - {pin}{tail}"],
            [f"No. {n}", f"{m}th Cross" if m > 3 else "1st Main", area, f"{city}-{pin}{tail}"],
            [f"{r.choice('ABCD')}-{n}", building, "near the water tank", area, f"{city} {pin}{tail}"],
            [str(n), building, area, city],
            [f"Village {village}", f"Post {village}", f"Dist. {district}", f"{state} {code}{tail}"],
        ]
    )
    if language == "hinglish":
        return " ".join(parts).lower() if r.random() < 0.4 else ", ".join(parts)
    return (",\n" if r.random() < 0.15 else ", ").join(parts)


def _amount(r: random.Random, hindi: bool, small: bool = False) -> str:
    """`small` is for a month's rent, a bill, a fine or a card payment, which nobody pays in lakhs."""
    lakhs, rest = divmod(r.randrange(1000, 25_000, 50) if small else r.randrange(30_000, 999_999, 50), 100_000)
    text = f"{lakhs},{rest // 1000:02d},{rest % 1000:03d}" if lakhs else f"{rest:,}"
    if hindi:
        return r.choice([f"₹{text}", f"{text} रुपये", f"रु. {text}"])
    shapes = [f"Rs {text}", f"₹{text}", f"INR {text}.00", f"Rs. {text}/-"]
    return r.choice(shapes if small else [*shapes, f"{r.randint(2, 90)}.5 lakh"])


def _date(r: random.Random, hindi: bool) -> str:
    d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(2023, 2026)
    month = MONTHS["hi" if hindi else "en"][m - 1]
    return r.choice(
        [f"{d} {month} {y}", f"{d} {month}", f"{d:02d}/{m:02d}/{y}", f"{d:02d}-{m:02d}-{y}", f"{y}-{m:02d}-{d:02d}"]
    )


def _order(r: random.Random) -> str:
    """Long numbers, some of them as long as an id, but none that could be one: no Aadhaar, mobile or card starts with 1."""
    tempting = [
        f"1{_digits(r, 9)}",
        f"1{_digits(r, 11)}",
        f"171-{_digits(r, 7)}-{_digits(r, 7)}",
        f"OD1{_digits(r, 11)}",
    ]
    return r.choice(
        [*tempting, f"#{r.randint(10000, 99999)}", f"INV-2025-{_digits(r, 4)}", f"PO/{_digits(r, 4)}/25-26"]
    )


def _clause(r: random.Random, hindi: bool) -> str:
    a, b = r.randint(2, 40), r.randint(1, 9)
    if hindi:
        return r.choice([f"धारा {a * 5}", f"धारा {a}(ख)", f"खंड {a}.{b}", f"नियम {a}({b})"])
    return r.choice(
        [f"clause {a}.{b}", f"clause {a}.{b}(c)", f"Section {a * 5}", f"Article {a}", "Schedule IV", f"para {a}"]
    )


DETAIL: dict[str, Callable[[random.Random], str]] = {
    "phone": _phone,
    "abroad": _abroad,
    "aadhaar": _aadhaar,
    "card": _card,
    "iban": _iban,
    "gstin": _gstin,
    "ssn": _ssn,
    "passport": _passport,
    "voter": _voter,
    "licence": _licence,
    "vehicle": _vehicle,
    "account": _account,
    "ifsc": _ifsc,
    "password": _password,
    "otp": _otp,
    "pin": lambda r: _digits(r, 4),
}
OF_PERSON: dict[str, Callable[[random.Random, Person], str]] = {"email": _email, "upi": _upi, "pan": _pan}
FILLER: dict[str, Callable[[random.Random, bool], str]] = {
    "amount": _amount,
    "small": lambda r, hindi: _amount(r, hindi, small=True),
    "crore": lambda r, hindi: f"Rs {r.randint(12, 2400):,} crore",
    "date": _date,
    "clause": _clause,
    "order": lambda r, hindi: _order(r),
    "page": lambda r, hindi: str(r.randint(2, 180)),
    "n": lambda r, hindi: str(r.randint(2, 11)),
    "standard": lambda r, hindi: r.choice(STANDARDS),
    "certificate": lambda r, hindi: r.choice(CERTIFICATES),
    "product": lambda r, hindi: r.choice([*DEVICES, *SHEETS, "Windows 11"]),
    "device": lambda r, hindi: r.choice(DEVICES),
    "sheets": lambda r, hindi: r.choice(SHEETS),
    "shop": lambda r, hindi: r.choice(SHOPS),
    "company": lambda r, hindi: r.choice(COMPANIES["hi" if hindi else "en"]),
    "place": lambda r, hindi: r.choice(PLACES["hi" if hindi else "en"]),
    "city": lambda r, hindi: r.choice(CITIES["hi" if hindi else "en"]),
}
TURNS = {  # how often a sentence with this detail comes up, where a sentence without any of them comes up twice
    **dict.fromkeys(("passport", "voter", "licence"), 4),
    **dict.fromkeys("aadhaar pan card iban ssn gstin ifsc vehicle upi abroad".split(), 3),
}


def _turns(r: random.Random, sentences: list[str]) -> Iterator[str]:
    """All the sentences in a new order each round, those with a rarer detail more often.

    Plain draws left some kinds with ten examples, where one miss is ten points. The names keep at least the share they
    had in the first set, so the rarer kinds do not make the bar easier.
    """
    deck = [s for s in sentences for _ in range(max([2, *(TURNS.get(slot, 2) for slot in re.findall(r"{(\w+)}", s))]))]
    while True:
        yield from r.sample(deck, len(deck))


def _snippet(r: random.Random, sentence: str, language: str) -> Snippet:
    hindi = language == "hi"
    person = _person(r, "{woman}" in sentence or ("{man}" not in sentence and r.random() < 0.5))
    in_nagari = hindi and r.random() < 0.9
    native = hindi and r.random() < 0.25
    casing = r.random()
    lower = casing < {"en": 0.12, "hinglish": 0.4, "hi": 0}[language]
    upper = casing > {"en": 0.95, "hinglish": 0.97, "hi": 1}[language]
    text, labels = "", []
    for part in re.split(r"(\{\w+\})", sentence):
        slot = part[1:-1] if part.startswith("{") else ""
        if not slot:
            text += part
            continue
        if KINDS.get(slot) == "PERSON":
            whose = _person(r, r.random() < 0.5) if slot == "other" else person
            short = {"first": whose.first, "surname": whose.last}.get(slot)
            value = short[in_nagari] if short else _name(r, whose, in_nagari)
            value = value.lower() if lower else value.upper() if upper else value
        elif slot == "address":
            value = _address(r, language)
        elif slot in OF_PERSON:
            value = OF_PERSON[slot](r, person)
        elif slot in DETAIL:
            value = DETAIL[slot](r)
        else:
            value = FILLER[slot](r, hindi)
        if native and slot in NATIVE:
            value = value.translate(NATIVE_DIGITS)
        if slot in KINDS:
            labels.append((len(text), len(text) + len(value), KINDS[slot]))
        text += value
    return Snippet(text, tuple(labels), language)


def build(n: int, seed: int) -> list[Snippet]:
    """The same languages in the same shares as the first set, with one snippet in four holding no detail at all.

    A label runs over the detail and nothing else: a name without its title, a password without the word before it, an
    address from the house to the PIN code. Company and place names are not labelled: they are there to tempt.
    No text comes twice, so one wrong replacement is not counted again and again.
    """
    r = random.Random(seed)
    details = {language: _turns(r, sentences) for language, sentences in DETAILS.items()}
    plain = {language: _turns(r, sentences) for language, sentences in PLAIN.items()}
    out: dict[str, Snippet] = {}
    while len(out) < n:
        language = ("en", "en", "hinglish", "hi")[len(out) % 4]
        turns = (plain if r.random() < 0.25 else details)[language]
        snippet = _snippet(r, next(turns), language)
        while snippet.text in out:
            snippet = _snippet(r, next(turns), language)
        out[snippet.text] = snippet
    return list(out.values())
