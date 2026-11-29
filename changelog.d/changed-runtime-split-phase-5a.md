- The credit tools (`check_balance`, `purchase_credits`, `check_payment`,
  `restore_credits`, `account_statement`, `account_statement_infographic`) register
  from `tollbooth/tools/credits.py`, and `report_issue` from
  `tollbooth/tools/report_issue.py`, instead of inline in `register_standard_tools`.
  The credit module takes `slug` and `service_name` as keyword-only arguments, the
  first module to do so. Names, schemas, descriptions and order are unchanged; the
  tool-surface snapshot is identical.
