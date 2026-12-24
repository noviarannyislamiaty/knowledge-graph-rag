# Atlas Billing Design Notes
Atlas Billing generates invoices for every shipment.
Atlas Billing depends on Vendrix Payments for card processing.
The service also calls Cobalt Ledger to record every charge.
Atlas relies on Garnet Auth for user sessions.
Invoices are rendered as PDF files and archived for seven years.
