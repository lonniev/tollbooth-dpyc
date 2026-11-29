- The coupon tools (`mint_coupon`, `list_coupons`, `update_coupon`, `delete_coupon`,
  `redeem_coupon`, `list_my_coupons`, `forget_coupon`) register from
  `tollbooth/tools/coupons.py`, beside the bodies they delegate to, instead of
  inline in `register_standard_tools`. Names, schemas, descriptions and order are
  unchanged; the tool-surface snapshot is identical.
